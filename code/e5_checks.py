"""Two robustness checks (same-image scale comparison; SeaDronesSee leave-one-video-out).
(1) Input-scale E3 SeaDronesSee detections re-scored on the same 270 images as E4 native (runs/e4_native_sds),
    so that the stale-map loss at input and native scale is compared on one image set (paired over the same video draws).
(2) Leave-one-video-out on SeaDronesSee E3 (1,780 images): weak-strong and clean-rand with each video group dropped.
Writes runs/e5_checks.md."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import ci_g2
import e0_score as S
import e3_missing as M
import e3_sds as T

R = Path(__file__).resolve().parent.parent / 'runs'
ARMS = ('none', 'all', 'miss_strong', 'miss_rand', 'miss_weak')
_C = {}


def preds(rows, remap):
    out = []
    for i, x1, y1, x2, y2, s, c in rows:
        j = remap.get(int(i))
        if j is not None:
            out.append(dict(image_id=j + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s)))
    return out


def init(mode):
    z = np.load(R / 'e3_sds' / 'det.npz'); full = [str(n) for n in z['names']]
    if mode == 'sub':
        names = [str(n) for n in np.load(R / 'e4_native_sds' / 'det.npz')['names']]
        coco, w = T.gt_and_weights(names)
    else:
        names = full
        coco, _ = T.gt_and_weights(names)
        gi = np.array([T.GLIST.index(T.GROUPS[n]) for n in names])
        w = np.vstack([np.ones(len(names), np.int64)] + [(gi != g).astype(np.int64) for g in range(len(T.GLIST))])
    pos = {n: k for k, n in enumerate(names)}
    _C.update(z=z, coco=coco, w=w, remap={i: pos[n] for i, n in enumerate(full) if n in pos})


def job(a):
    mode, k = a
    if not _C:
        init(mode)
    return (mode, k), ci_g2.score(_C['coco'], preds(_C['z'][k], _C['remap']), _C['w'])


if __name__ == '__main__':
    keys = ['clean'] + [M.key(d, r, a) for d in (0.0003, 0.0025, 0.01) for r in M.SEEDS for a in ARMS]
    sub_keys = ['clean'] + [M.key(d, r, a) for d in (0.0003, 0.0025) for r in M.SEEDS for a in ARMS]
    res = {}
    for mode, ks in (('sub', sub_keys), ('lovo', keys)):
        _C.clear()
        with ProcessPoolExecutor(4) as pool:
            res.update(dict(pool.map(job, [(mode, k) for k in ks])))
    g = lambda mode, d, a: np.mean([res[mode, M.key(d, r, a)][:, 1] for r in M.SEEDS], 0)
    nat = np.load(R / 'e4_native_sds' / 'scores.npz')
    gn = lambda d, a: np.mean([nat[M.key(d, r, a)][:, 1] for r in M.SEEDS], 0)
    L = ['# E5 checks (2026-12-14)', '', '## (1) Same 270 SeaDronesSee images: stale-map loss at input vs native scale', '',
         'AP_small points; 95% paired bootstrap over the 8 video groups (2,000 draws, same draws in both pipelines).', '',
         '| density | input: clean - none | input: clean - stale | native: clean - none | native: clean - stale | input - native (stale loss) |',
         '| --- | --- | --- | --- | --- | --- |']
    for d in (0.0003, 0.0025):
        ci_ = res['sub', 'clean'][:, 1]; cn = nat['clean'][:, 1]
        li, ln = ci_ - g('sub', d, 'miss_rand'), cn - gn(d, 'miss_rand')
        L.append(f'| {d*100:g}% | {S.fmt(ci_ - g("sub", d, "none"))} | {S.fmt(li)} | {S.fmt(cn - gn(d, "none"))} | {S.fmt(ln)} | {S.fmt(li - ln)} |')
    L += ['', '## (2) SeaDronesSee leave-one-video-out (1,780 images)', '', 'Row 0 = all 8 videos; other rows drop one video group.', '',
          '| dropped | weak - strong 0.25% | weak - strong 1% | clean - stale 0.03% | clean - stale 0.25% |', '| --- | --- | --- | --- | --- |']
    c = res['lovo', 'clean'][:, 1]
    cols = [g('lovo', .0025, 'miss_weak') - g('lovo', .0025, 'miss_strong'), g('lovo', .01, 'miss_weak') - g('lovo', .01, 'miss_strong'),
            c - g('lovo', .0003, 'miss_rand'), c - g('lovo', .0025, 'miss_rand')]
    for j, name in enumerate(['(none)'] + list(T.GLIST)):
        L.append(f'| {name} | ' + ' | '.join(f'{x[j]:+.2f}' for x in cols) + ' |')
    L.append('| min over drops | ' + ' | '.join(f'{x[1:].min():+.2f}' for x in cols) + ' |')
    (R / 'e5_checks.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L).encode('ascii', 'replace').decode())
