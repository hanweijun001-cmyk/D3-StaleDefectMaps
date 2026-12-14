"""Pick SeaDronesSee frames for the Fig. 1 teaser: where missing strong defects hurt and refresh helps."""
import json, numpy as np, e3_missing as M, e3_sds as T
from pathlib import Path
R = Path('../runs')
a = np.load(R / 'e3_sds/det.npz'); b = np.load(R / 'e3_sds_refresh/det.npz')
na = [str(n) for n in a['names']]; nb = [str(n) for n in b['names']]
g = json.loads(T.GT.read_text(encoding='utf-8')); fid = {im['file_name']: im['id'] for im in g['images']}
gt = {}
for an in g['annotations']:
    gt.setdefault(an['image_id'], []).append(an['bbox'])
def iou(p, q):
    x1, y1 = max(p[0], q[0]), max(p[1], q[1]); x2, y2 = min(p[0] + p[2], q[0] + q[2]), min(p[1] + p[3], q[1] + q[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); return i / (p[2] * p[3] + q[2] * q[3] - i + 1e-9)
def tpfp(z, key, idx, name, th=.3):
    rows = z[key][z[key][:, 0] == idx]; rows = rows[rows[:, 5] >= th]
    G = [x for x in gt.get(fid[name], []) if x[2] * x[3] < 32 * 32]
    tp = fp = 0; used = set()
    for r in rows:
        bb = [r[1], r[2], r[3] - r[1], r[4] - r[2]]; best = max(((iou(bb, x), j) for j, x in enumerate(G)), default=(0, -1))
        if best[0] >= .5 and best[1] not in used: tp += 1; used.add(best[1])
        elif max((iou(bb, x) for x in gt.get(fid[name], [])), default=0) < .1: fp += 1
    return tp, fp, len(G)
for d in (0.0025, 0.01):
    out = []
    for j, n in enumerate(nb):
        i = na.index(n)
        s = tpfp(a, M.key(d, 0, 'miss_strong'), i, n); w = tpfp(a, M.key(d, 0, 'miss_weak'), i, n)
        st = tpfp(b, M.key(d, 0, 'stale'), j, n); rf = tpfp(b, M.key(d, 0, 'refreshed'), j, n); tr = tpfp(b, M.key(d, 0, 'all'), j, n)
        if s[2] < 2: continue
        sc = (w[0] - s[0]) + (rf[0] - st[0]) + .5 * (s[1] - w[1]) + .5 * (st[1] - rf[1])
        out.append((sc, n, T.GROUPS[n].split('|')[2], s, w, st, rf, tr))
    out.sort(key=lambda t: -t[0])
    print('density', d)
    for o in out[:8]: print(o)
