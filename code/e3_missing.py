"""D3 E3: which missing defects cost small-object AP?

Same true defect set, same number of unlisted sites; only WHICH sites are missing from the map changes.
UAVDT test frames after the E0 refresh window (1,309 frames, 20 sequences), detector runs/e1/uavdt/R0 (seed 42).
Sensor per (sequence, density, seed): n = density * Bayer sites, random positions, fixed for all frames;
strength thirds: weak offset U[.02,.10], mid U[.10,.50], saturated (+1, clipped). Map lists 2/3, misses n/3:
  miss_strong = the n/3 largest offsets | miss_rand = random n/3 | miss_weak = the n/3 smallest offsets.
Arms per sensor: none (no DPC), all (DPC on the true set), miss_strong, miss_rand, miss_weak; plus clean once.
Ignored boxes are removed BEFORE the 100-per-class cap (audit fix).
Usage: python e3_missing.py eval   -> runs/e3/det.npz
       python e3_missing.py score  -> runs/e3/e3_results.md (paired sequence bootstrap, 2,000 draws)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ci_g2
import e0_eval as V
import e0_score as S
from e0_score_later import subset
from eval_g2 import dpc, read_frame

OUT = V.RUNS / 'e3'
DENS = (0.0003, 0.0025, 0.01)
SEEDS = (0, 1, 2)
STRENGTH = ((0.02, 0.10), (0.10, 0.50), (1.0, 1.0))
MISS = ('miss_strong', 'miss_rand', 'miss_weak')
ARMS = ('none', 'all') + MISS


def key(d, r, arm):
    return f'd{d * 100:g}_r{r}_{arm}'


def sensor(seq, hc, wc, d, r):
    rng = np.random.default_rng(np.random.SeedSequence([int(seq[1:]), DENS.index(d), r, 20261213]))
    n = round(d * hc * wc); n -= n % 3
    pos = rng.choice(hc * wc, n, replace=False)  # random order: ties among saturated sites break at random
    off = np.concatenate([rng.uniform(lo, hi, n // 3) for lo, hi in STRENGTH]).astype(np.float32)
    true = np.zeros(hc * wc, bool); true[pos] = True
    order = np.argsort(-off, kind='stable'); m = n // 3
    miss = dict(miss_strong=order[:m], miss_weak=order[::-1][:m], miss_rand=rng.choice(n, m, replace=False))
    maps = {'all': true.reshape(hc, wc)}
    for k, idx in miss.items():
        x = true.copy(); x[pos[idx]] = False; maps[k] = x.reshape(hc, wc)
    return dict(pos=pos, off=off, maps=maps, n=n)


def predict(engine, run, x, fr, m, bay=None):
    b = engine.predict(run, x, fr, bay)  # V.TOPK is lifted below, so this is the full NMS output
    b = b[V.keep(b, m)]
    out = [q[np.argsort(-q[:, 4], kind='stable')[:100]] for c in range(3) if len(q := b[b[:, 5] == c])]
    return np.concatenate(out) if out else np.zeros((0, 6), np.float32)


def evaluate():
    V.TOPK = 10 ** 9
    OUT.mkdir(parents=True, exist_ok=True)
    keep_idx, names = subset()
    if len(sys.argv) > 2:
        names = names[::len(names) // int(sys.argv[2])][:int(sys.argv[2])]; OUT.joinpath('smoke').mkdir(exist_ok=True)
    paths = [V.DS / 'images' / 'test' / n for n in names]
    ign = json.loads((V.DS / 'ignore_test.json').read_text(encoding='utf-8'))
    eng = V.Engine(); torch = eng.torch; t0 = time.time()
    det = {k: [] for k in ['clean'] + [key(d, r, a) for d in DENS for r in SEEDS for a in ARMS]}
    sensors, stats = {}, {}
    with torch.inference_mode():
        for i, p in enumerate(paths):
            seq = p.name.split('_')[0]; fr = read_frame(p); x = eng.tensor(fr.bgr)
            m = V.ignore_mask(ign[p.name], fr.h, fr.w) if ign.get(p.name) else None
            det['clean'].append(np.c_[np.full(len(b := predict(eng, 'R0', x, fr, m)), i), b])
            full = eng.bayer_from_rgb(x)[0, 0].cpu().numpy(); hc, wc = fr.hc, fr.wc
            for d in DENS:
                for r in SEEDS:
                    if (seq, d, r) not in sensors:
                        sensors[(seq, d, r)] = sn = sensor(seq, hc, wc, d, r)
                        stats[f'{seq}_{key(d, r, "n")}'] = sn['n']
                    sn = sensors[(seq, d, r)]
                    defect = full.copy(); crop = defect[:hc, :wc].reshape(-1)
                    crop[sn['pos']] = np.minimum(1, crop[sn['pos']] + sn['off']); defect[:hc, :wc] = crop.reshape(hc, wc)
                    for a in ARMS:
                        bay = defect
                        if a != 'none':
                            bay = defect.copy(); bay[:hc, :wc] = dpc(defect[:hc, :wc], sn['maps'][a].astype(np.uint8))
                        b = predict(eng, 'R0', x, fr, m, bay)
                        det[key(d, r, a)].append(np.c_[np.full(len(b), i), b])
            if i % 100 == 0:
                print(f'{i}/{len(paths)} {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(OUT / ('smoke/det.npz' if len(sys.argv) > 2 else 'det.npz'), names=np.array(names), stats=json.dumps(stats), **{k: np.concatenate(v) for k, v in det.items()})
    print('done', time.time() - t0)


_C = {}


def job(k):
    if not _C:
        z = np.load(OUT / 'det.npz'); _C['z'] = z
        _C['coco'], _C['w'], _ = S.gt_and_weights([str(n) for n in z['names']])
    p = [dict(image_id=int(i) + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
         for i, x1, y1, x2, y2, s, c in _C['z'][k]]
    return k, ci_g2.score(_C['coco'], p, _C['w'])


def score():
    keys = [k for k in np.load(OUT / 'det.npz').files if k not in ('names', 'stats')]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, keys))
    np.savez_compressed(OUT / 'scores.npz', **res)
    L = ['# E3: which missing defects cost AP? UAVDT test, 1,309 frames after the refresh window, R0 seed 42', '',
         'Points; mean over 3 sensor seeds; 95% paired sequence-bootstrap CIs (2,000 draws). Map misses 1/3 of the true sites.', '']
    for col, mname in ((1, 'AP_small'), (0, 'AP')):
        L += [f'## {mname}', '', f"Clean {res['clean'][0, col]:.2f}", '',
              '| density | none | all | miss_strong | miss_rand | miss_weak | weak − strong | all − rand | rand − strong | per seed weak − strong |',
              '|' + ' --- |' * 10]
        for d in DENS:
            g = lambda a: np.mean([res[key(d, r, a)][:, col] for r in SEEDS], 0)
            per = ' / '.join(f"{res[key(d, r, 'miss_weak')][0, col] - res[key(d, r, 'miss_strong')][0, col]:+.2f}" for r in SEEDS)
            L.append(f'| {d * 100:g}% | ' + ' | '.join(f'{g(a)[0]:.2f}' for a in ARMS) + ' | ' +
                     ' | '.join(S.fmt(g(x) - g(y)) for x, y in (('miss_weak', 'miss_strong'), ('all', 'miss_rand'), ('miss_rand', 'miss_strong'))) + f' | {per} |')
        L.append('')
    (OUT / 'e3_results.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L).encode('ascii', 'replace').decode())


if __name__ == '__main__':
    {'eval': evaluate, 'score': score}[sys.argv[1]]()
