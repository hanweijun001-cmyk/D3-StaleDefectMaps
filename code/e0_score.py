"""Score E0-AP detections: IVC scorer (ci_g2.score), paired sequence bootstrap 2,000 draws.
Writes runs/e0/ap/e0_ap_results.md.  Usage: python e0_score.py [--workers 6]
"""
import argparse
import contextlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

import ci_g2
from e0_eval import ARMS, CLEAN, DS, OUT, SETTINGS, ignore_mask, keep, tag

_S = {}


def gt_and_weights(names):
    ign = json.loads((DS / 'ignore_test.json').read_text(encoding='utf-8'))
    images, anns = [], []
    for i, n in enumerate(names):
        h, w = 540, 1024
        images.append(dict(id=i + 1, file_name=n, height=h, width=w))
        rows = np.loadtxt(DS / 'labels' / 'test' / (Path(n).stem + '.txt'), ndmin=2)
        if not rows.size:
            continue
        c, cx, cy, bw, bh = rows.T
        box = np.c_[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        ok = keep(box, ignore_mask(ign[n], h, w)) if ign.get(n) else np.ones(len(box), bool)
        for (x1, y1, x2, y2), k in zip(box[ok], c[ok]):
            anns.append(dict(id=len(anns) + 1, image_id=i + 1, category_id=int(k) + 1,
                             bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
    gt = dict(images=images, annotations=anns, categories=[dict(id=i, name=str(i)) for i in (1, 2, 3)])
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
    draws, nseq = ci_g2.draws_for(names)
    return coco, np.vstack((np.ones(len(names), np.int64), draws)), nseq


def _job(file, arm):
    if not _S:
        names = list(np.load(OUT / 'clean.npz')['names'])
        _S['coco'], _S['w'], _ = gt_and_weights(names)
    d = np.load(OUT / file)[arm]
    preds = [dict(image_id=int(i) + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                  score=float(s)) for i, x1, y1, x2, y2, s, c in d]
    return file, arm, ci_g2.score(_S['coco'], preds, _S['w'])  # (draws+1, 2): AP, AP_small (points)


def fmt(v):
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return f'{v[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    names = list(np.load(OUT / 'clean.npz')['names'])
    _, _, nseq = gt_and_weights(names)
    jobs = [('clean.npz', arm) for arm in CLEAN] + [(f'{tag(*st)}.npz', arm) for st in SETTINGS for arm in ARMS]
    res = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for f, arm, v in pool.map(_job, *zip(*jobs)):
            res[f, arm] = v
            print(f, arm, f'{v[0, 1]:.2f}', flush=True)
    np.savez_compressed(OUT / 'scores.npz', **{f'{f}|{arm}': v for (f, arm), v in res.items()})
    for col, metric in ((1, 'AP_small'), (0, 'AP')):
        L = [f'# E0-AP on UAVDT test ({len(names)} frames, {nseq} sequences), {metric}', '',
             'Points; 95% paired sequence-bootstrap percentile CIs (2,000 draws). Refresh: k = 20 noisy RAW frames, '
             'cross score, tau = 0.09 (chosen on train sequences).', '',
             '| Clean | ' + ' | '.join(f'{arm} {res["clean.npz", arm][0, col]:.2f}' for arm in CLEAN) + ' |', '',
             '| Setting | refresh recall | refresh FP | ' + ' | '.join(ARMS) + ' |', '| --- |' + ' --- |' * (len(ARMS) + 2)]
        for st in SETTINGS:
            f = f'{tag(*st)}.npz'
            stats = json.loads(str(np.load(OUT / f)['stats']))
            rec = sum(x['tp'] for x in stats) / max(sum(x['n_unlisted'] for x in stats), 1)
            fp = sum(x['fp'] for x in stats) / len(stats)
            L.append(f'| {tag(*st)} | {rec:.3f} | {fp:.0f}/seq | ' + ' | '.join(f'{res[f, arm][0, col]:.2f}' for arm in ARMS) + ' |')
        comps = [('A3r − A3 (refresh gain, R0)', 'A3r', 'A3'), ('A3o − A3r (left to oracle)', 'A3o', 'A3r'),
                 ('A7 − A3 (robust training gain)', 'A7', 'A3'), ('A3r − A7 (refresh vs robust)', 'A3r', 'A7'),
                 ('A7r − A7 (refresh on top of robust)', 'A7r', 'A7'), ('A7r − A3r', 'A7r', 'A3r')]
        L += ['', '| Setting | ' + ' | '.join(c[0] for c in comps) + ' |', '| --- |' + ' --- |' * len(comps)]
        for st in SETTINGS:
            f = f'{tag(*st)}.npz'
            L.append(f'| {tag(*st)} | ' + ' | '.join(fmt(res[f, x][:, col] - res[f, y][:, col]) for _, x, y in comps) + ' |')
        with open(OUT / 'e0_ap_results.md', 'a' if col == 0 else 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(L) + '\n\n')
    print('saved', OUT / 'e0_ap_results.md')


if __name__ == '__main__':
    main()
