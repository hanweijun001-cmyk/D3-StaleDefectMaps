"""Leave-one-sequence-out check of E3 (UAVDT): weak - strong AP_small with each test sequence removed.
Uses weight rows (1 for kept images, 0 for the dropped sequence) in ci_g2.score; output runs/e3/e3_loso.md."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ci_g2, e0_score as S, e3_missing as M

_C = {}
def job(k):
    if not _C:
        z = np.load(M.OUT / 'det.npz'); names = [str(n) for n in z['names']]; _C['z'] = z
        _C['coco'], _, _ = S.gt_and_weights(names)
        seq = np.array([n.split('_')[0] for n in names]); _C['seqs'] = sorted(set(seq))
        _C['w'] = np.vstack([np.ones(len(names), np.int64)] + [(seq != q).astype(np.int64) for q in _C['seqs']])
    p = [dict(image_id=int(i) + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
         for i, x1, y1, x2, y2, s, c in _C['z'][k]]
    return k, ci_g2.score(_C['coco'], p, _C['w'])[:, 1], _C['seqs']

if __name__ == '__main__':
    keys = [M.key(d, r, a) for d in (0.0025, 0.01) for r in M.SEEDS for a in ('miss_strong', 'miss_weak')]
    with ProcessPoolExecutor(3) as pool:
        out = list(pool.map(job, keys))
    res = {k: v for k, v, _ in out}; seqs = out[0][2]; L = ['| dropped | weak - strong 0.25% | weak - strong 1% |', '| --- | --- | --- |']
    diff = {d: np.mean([res[M.key(d, r, 'miss_weak')] - res[M.key(d, r, 'miss_strong')] for r in M.SEEDS], 0) for d in (0.0025, 0.01)}
    for j, q in enumerate(['(none)'] + seqs):
        L.append(f'| {q} | {diff[0.0025][j]:+.2f} | {diff[0.01][j]:+.2f} |')
    L.append(f"| min over drops | {diff[0.0025][1:].min():+.2f} | {diff[0.01][1:].min():+.2f} |")
    (M.OUT / 'e3_loso.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L))
