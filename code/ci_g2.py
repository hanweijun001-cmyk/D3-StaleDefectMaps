"""Score the D3 G2 VisDrone archives and report paired sequence-bootstrap CIs."""
import argparse
import contextlib
import csv
import io
import json
import logging
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.stats import spearmanr

from eval_g2 import CLEAN_RUNS, DEFAULT_OUT, DEFECT_ARMS, DEFECT_CONDITIONS, STALENESS, VAL_COUNT, archive_path
from fast_ap2 import score_all
from metrics_thesis import cache, cached_ap

RESAMPLES = 2000
BOOTSTRAP_SEED = 20261117
AP_SMALL = 1


def draws_for(filenames):
    # IVC realmap_ci.draws_for, with the constants from IVC bootstrap.py.
    groups = [name.split('_', 1)[0] for name in filenames]
    names = sorted(set(groups))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty((RESAMPLES, len(names)), dtype=np.int64)
    for rep in range(RESAMPLES):
        drawn = rng.integers(len(names), size=len(names))
        draws[rep] = np.bincount(drawn, minlength=len(names))
    groups_index = np.array([names.index(group) for group in groups])
    return draws[:, groups_index], len(names)


def score(coco_gt, predictions, weights):
    # Match as in IVC metrics_thesis.evaluate. COCO uses an inclusive area upper
    # bound, so move it one float below 32^2 for the strict G2 definition.
    with contextlib.redirect_stdout(io.StringIO()):
        if predictions:
            detections = coco_gt.loadRes(predictions)
        else:
            detections = COCO()
            detections.dataset = dict(images=coco_gt.dataset['images'],
                                      categories=coco_gt.dataset['categories'], annotations=[])
            detections.createIndex()
        ev = COCOeval(coco_gt, detections, 'bbox')
        ev.params.maxDets = [1, 10, 100]
        ev.params.areaRng[1][1] = np.nextafter(32.0**2, -np.inf)
        ev.evaluate()
    matches = cache(ev)
    # AP50 has no use in G2. Supply one empty category list for its output column.
    values = score_all(dict(cc=matches, cc50=[[]]), weights)[:, :2]
    if not np.allclose(values[0], cached_ap(matches, weights[0]), atol=1e-9, rtol=0, equal_nan=True):
        raise RuntimeError('IVC fast bootstrap score disagrees with the unweighted thesis cache')
    return values


def read_json(archive, name):
    with archive.open(name) as file:
        return json.load(file)


def score_pass(path, condition, s, filenames, arms, coco_gt, weights):
    scores = {}
    with ZipFile(path) as archive:
        metadata = read_json(archive, 'manifest.json')
        expected = dict(schema=1, filenames=filenames, condition=condition, s=s)
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Schema, pass or image pairing mismatch in {path}')
        for arm in arms:
            logging.info('Scoring %s %s', path.name, arm)
            scores[arm] = score(coco_gt, read_json(archive, f'{arm}.json'), weights)
    return scores, metadata


def write_csv(path, defect, clean):
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('arm', 'condition', 's', 'AP', 'AP_small'))
        for arm, values in clean.items():
            writer.writerow((arm, 'clean', '', *values[0]))
        for (condition, s), scores in defect.items():
            for arm, values in scores.items():
                writer.writerow((arm, condition, f'{s:g}', *values[0]))


def table(lines, headers, rows):
    lines.append('| ' + ' | '.join(headers) + ' |')
    lines.append('| ' + ' | '.join('---' for _ in headers) + ' |')
    for row in rows:
        lines.append('| ' + ' | '.join(map(str, row)) + ' |')
    lines.append('')


def ci_row(s, name, values):
    draws = values[1:]
    finite = draws[np.isfinite(draws)]
    if finite.size:
        low, high = np.percentile(finite, [2.5, 97.5])
        interval = f'[{low:+.3f}, {high:+.3f}]'
    else:
        interval = 'undefined'
    return s, name, f'{values[0]:+.3f}', interval, f'{finite.size}/{RESAMPLES}'


def learned_checks(lines, pooled, costs, learned, ha, p0):
    l_vs_a7 = {s: float(pooled[s][learned][0] - pooled[s]['A7'][0]) for s in STALENESS}
    gain_06, gain_03 = l_vs_a7[.6], l_vs_a7[.3]
    clean_cost = float(costs[f'{learned}_clean'][0])
    hb = gain_06 >= .5 and gain_03 >= 0 and clean_cost >= -.5
    lead_0 = float(np.maximum(pooled[0.]['A3'][0], pooled[0.]['A7'][0]) - pooled[0.][learned][0])
    flip_06 = float(pooled[.6][learned][0] - np.maximum(pooled[.6]['A3'][0], pooled[.6]['A7'][0]))
    hc = lead_0 >= .3 and flip_06 >= .3
    lines.extend([
        f'- P0 for L = {learned} is **{str(p0[learned]).lower()}** (clean cost {clean_cost:+.6f}).',
        f'- Hb is **{str(hb).lower()}**. L − A7 is {gain_06:+.6f} at s = 0.6 (≥ 0.5) and '
        f'{gain_03:+.6f} at s = 0.3 (≥ 0). L clean − A0 is {clean_cost:+.6f} (≥ −0.5).',
        f'- Hc is **{str(hc).lower()}**. max(A3, A7) − L at s = 0 is {lead_0:+.6f} and '
        f'L − max(A3, A7) at s = 0.6 is {flip_06:+.6f} (both ≥ 0.3).',
    ])

    learned_stopped = not any(p0.values())
    active = tuple(a for a in DEFECT_ARMS if not learned_stopped or a not in ('A5', 'A6'))
    spans = {s: float(np.ptp([pooled[s][a][0] for a in active])) for s in STALENESS}
    close = all(span <= .3 for span in spans.values())
    a7_dominates = not learned_stopped and all(gain <= 0 for gain in l_vs_a7.values())
    go = p0[learned] and (hb or hc)
    weak = (not p0[learned] or not (hb or hc)) and ha
    stop = close or (a7_dominates and not ha and not hb)
    lines.append('- Active-arm spans by s are ' + ', '.join(f'{s:g} = {span:.6f}' for s, span in spans.items()) + '.')
    if not learned_stopped:
        lines.append('- L − A7 by s is ' + ', '.join(f'{s:g} = {gain:+.6f}' for s, gain in l_vs_a7.items()) + '.')
    outcomes = [name for name, holds in [('GO', go), ('WEAK', weak), ('STOP', stop)] if holds]
    if len(outcomes) > 1:
        lines.append(f'- Outcome unresolved. The protocol gives no priority among {", ".join(outcomes)}.')
    elif outcomes:
        lines.append(f'- Outcome is **{outcomes[0]}**.')
    elif learned_stopped:
        lines.append('- Outcome unresolved. Both learned arms fail P0, and neither WEAK nor STOP fires.')
    else:
        lines.append('- Outcome is **INCONCLUSIVE**.')
    lines.append('')


def report(defect, clean, densities, image_count, cluster_count):
    # Keep draw order paired across conditions and arms. Row zero is the observed val set.
    pooled = {
        s: {arm: np.mean([defect[c, s][arm][:, AP_SMALL] for c in DEFECT_CONDITIONS], axis=0)
            for arm in DEFECT_ARMS}
        for s in STALENESS
    }
    a0 = clean['A0'][:, AP_SMALL]
    costs = {arm: v[:, AP_SMALL] - a0 for arm, v in clean.items() if arm != 'A0'}
    learned_points = {arm: pooled[.6][arm][0] for arm in ('A5', 'A6')}
    l_candidates = []
    if all(np.isfinite(list(learned_points.values()))):
        l_candidates = [arm for arm, point in learned_points.items() if point == max(learned_points.values())]

    lines = [
        '# D3 G2 pilot results', '',
        f'{image_count}/{VAL_COUNT} sorted VisDrone val images across {cluster_count} sequence prefixes. '
        f'AP and AP_small are in points. The paired percentile CIs use {RESAMPLES:,} resamples '
        f'with seed {BOOTSTRAP_SEED}.', '',
        '## Pooled AP_small', '',
    ]
    table(lines, ['Arm', *(f's = {s:g}' for s in STALENESS)],
          ([arm, *(f'{pooled[s][arm][0]:.3f}' for s in STALENESS)] for arm in DEFECT_ARMS))

    for s in (0., .6):
        lines.extend([f'## Per-condition AP_small at s = {s:g}', ''])
        table(lines, ['Condition', *DEFECT_ARMS],
              ([c, *(f'{defect[c, s][arm][0, AP_SMALL]:.3f}' for arm in DEFECT_ARMS)]
               for c in DEFECT_CONDITIONS))

    lines.extend(['## Clean evaluation', ''])
    table(lines, ['Arm', 'Run', 'AP', 'AP_small'],
          ([arm, CLEAN_RUNS[arm], f'{v[0, 0]:.3f}', f'{v[0, AP_SMALL]:.3f}'] for arm, v in clean.items()))

    lines.extend(['## Paired AP_small differences and 95% CIs', '',
                  'L is selected on val by pooled AP_small at s = 0.6 and held fixed across s and CI draws. '
                  'For max(A3, A7), take the larger pooled AP_small in each draw at the reported s.', ''])
    rows = []
    for s in STALENESS:
        scores = pooled[s]
        for a, b in [('A3', 'A2'), ('A7', 'A3'), ('A5', 'A7'), ('A6', 'A7')]:
            rows.append(ci_row(f'{s:g}', f'{a} − {b}', scores[a] - scores[b]))
        for learned in l_candidates:
            rows.append(ci_row(f'{s:g}', f'L ({learned}) − A7', scores[learned] - scores['A7']))
            rows.append(ci_row(f'{s:g}', f'max(A3, A7) − L ({learned})',
                               np.maximum(scores['A3'], scores['A7']) - scores[learned]))
    for arm, values in costs.items():
        rows.append(ci_row('clean', f'{arm} − A0', values))
    table(lines, ['s', 'Comparison', 'Difference', '95% CI', 'Finite draws'], rows)

    lines.extend(['## Protocol §6 checks', ''])
    if image_count != VAL_COUNT:
        lines.extend(['This limited run is a smoke check. Section 6 decisions require the full val set.', ''])
    elif not all(np.isfinite(values[0]) for scores in pooled.values() for values in scores.values()) or \
            not all(np.isfinite(values[0]) for values in costs.values()):
        lines.extend(['Section 6 checks are undefined because at least one point estimate is undefined.', ''])
    else:
        p0 = {arm: bool(costs[f'{arm}_clean'][0] >= -1.5) for arm in ('A5', 'A6')}
        ha_gain = float(pooled[0.]['A3'][0] - pooled[0.]['A2'][0])
        ha = ha_gain >= .3
        lines.extend([
            f'- P0 is **{str(all(p0.values())).lower()}** for both learned arms together. '
            + ' '.join(f'{a} {str(p0[a]).lower()} ({costs[f"{a}_clean"][0]:+.6f} vs −1.5).' for a in p0),
            f'- Ha is **{str(ha).lower()}**. A3 − A2 at s = 0 is {ha_gain:+.6f} (≥ 0.3).',
        ])
        if not any(p0.values()):
            lines.append('- Both learned arms fail P0. Outcome rules use the remaining arms.')
        if len(l_candidates) == 2:
            lines.append(
                f'- A5 and A6 tie at {learned_points["A5"]:.6f} at s = 0.6. '
                'The protocol gives no tie-break. The checks for each possible L follow.'
            )
        else:
            lines.append(
                f'- L = **{l_candidates[0]}**, selected at s = 0.6 '
                f'(A5 {learned_points["A5"]:.6f}, A6 {learned_points["A6"]:.6f}).'
            )
        for learned in l_candidates:
            learned_checks(lines, pooled, costs, learned, ha, p0)

    lines.extend(['## Hd at s = 0', '',
                  'Boundary density is the mean of the IVC per-image boundary-pixel fractions for M.', ''])
    density = [densities[c] for c in DEFECT_CONDITIONS]
    losses = [defect[c, 0.]['A1'][0, AP_SMALL] - defect[c, 0.]['A3'][0, AP_SMALL] for c in DEFECT_CONDITIONS]
    if np.all(np.isfinite(losses)) and np.ptp(density) > 0 and np.ptp(losses) > 0:
        rho = spearmanr(density, losses).statistic
        lines.extend([f'Spearman ρ = {rho:+.6f} across {len(losses)} conditions.', ''])
    else:
        lines.extend(['Spearman ρ is undefined for constant or missing values.', ''])
    table(lines, ['Condition', 'Boundary-pixel density', 'A1 − A3 AP_small'],
          ([c, f'{d:.8f}', f'{loss:+.6f}'] for c, d, loss in zip(DEFECT_CONDITIONS, density, losses)))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out
    markdown, csv_path = out / 'g2_results.md', out / 'g2_scores.csv'
    for target in (markdown, csv_path):
        if target.exists():
            raise FileExistsError(target)

    clean_path = archive_path(out, 'clean')
    with ZipFile(clean_path) as archive:
        filenames = read_json(archive, 'manifest.json')['filenames']
        gt = read_json(archive, 'ground_truth.json')
    if not filenames or filenames != sorted(set(filenames)) or len(filenames) > VAL_COUNT:
        raise ValueError('Invalid VisDrone filename list')
    if [(im['id'], im['file_name']) for im in gt['images']] != list(enumerate(filenames, 1)):
        raise ValueError('Ground truth is out of paired image order')
    for condition in DEFECT_CONDITIONS:
        for s in STALENESS:
            path = archive_path(out, condition, s)
            if not path.is_file():
                raise FileNotFoundError(path)
    logging.basicConfig(filename=out / 'eval.log', level=logging.INFO, encoding='utf-8',
                        format='%(asctime)s %(levelname)s %(message)s')
    weights, cluster_count = draws_for(filenames)
    weights = np.vstack((np.ones(len(filenames), dtype=np.int64), weights))
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
    clean, _ = score_pass(clean_path, 'clean', None, filenames, CLEAN_RUNS, coco_gt, weights)
    defect, densities = {}, {}
    for condition in DEFECT_CONDITIONS:
        for s in STALENESS:
            path = archive_path(out, condition, s)
            scores, metadata = score_pass(path, condition, s, filenames, DEFECT_ARMS, coco_gt, weights)
            defect[condition, s] = scores
            if s == 0:
                per_image = metadata['boundary_density']
                if len(per_image) != len(filenames) or any(not 0 <= d <= 1 for d in per_image):
                    raise ValueError(f'Invalid per-image boundary density in {path}')
                densities[condition] = math.fsum(per_image) / len(per_image)
    results = report(defect, clean, densities, len(filenames), cluster_count)
    write_csv(csv_path, defect, clean)
    with markdown.open('x', encoding='utf-8') as file:
        file.write(results)
    logging.info('Saved %s and %s', markdown.name, csv_path.name)


if __name__ == '__main__':
    main()
