"""Render the Fig. 1 teaser crops: SeaDronesSee 8112.jpg, 0.25%, sensor seed 0.
Image = the E3 input-scale pipeline (640 frame -> mosaic -> + defects -> DPC with a map -> bilinear demosaic);
boxes = stored detections (score >= 0.3) from runs/e3_sds and runs/e3_sds_refresh. Writes runs/teaser/teaser.npz."""
import sys; sys.argv = sys.argv[:1] + ["sds"]
import json, numpy as np, e3_missing as M, e3_sds as T, e3_sds_refresh as TR, e4_native as N4
from eval_g2 import dpc, read_frame
from pathlib import Path
R = Path('../runs'); NAME, D, SEED = '8112.jpg', 0.0025, 0
fr = read_frame(T.DATA / 'images' / 'test' / NAME); hc, wc = fr.hc, fr.wc
bay = N4.to_bayer(fr.bgr[:hc, :wc])
grp = T.GROUPS[NAME]; sid = 'S%04d' % (9000 + T.GLIST.index(grp))
sn = M.sensor(sid, hc, wc, D, SEED)
defect = bay.copy().reshape(-1); defect[sn['pos']] = np.minimum(1, defect[sn['pos']] + sn['off']); defect = defect.reshape(hc, wc)
_, ref = TR.build(grp, D, SEED)
maps = dict(miss_strong=sn['maps']['miss_strong'], stale=sn['maps']['miss_rand'], miss_weak=sn['maps']['miss_weak'], refreshed=ref['refreshed'], all=sn['maps']['all'])
sizes = json.loads((T.DATA / 'sizes.json').read_text(encoding='utf-8')); native_w = sizes[f'test/{NAME}'][1]
k = fr.r * fr.w / native_w  # native px -> 640-frame px
a = np.load(R / 'e3_sds/det.npz'); b = np.load(R / 'e3_sds_refresh/det.npz')
ia = [str(n) for n in a['names']].index(NAME); ib = [str(n) for n in b['names']].index(NAME)
src = dict(miss_strong=(a, ia, 'miss_strong'), stale=(b, ib, 'stale'), miss_weak=(a, ia, 'miss_weak'), refreshed=(b, ib, 'refreshed'), all=(b, ib, 'all'))
out = {}
for arm, m in maps.items():
    img = N4.demosaic(dpc(defect, m.astype(np.uint8)))
    z, i, key = src[arm]; rows = z[M.key(D, SEED, key)]; rows = rows[(rows[:, 0] == i) & (rows[:, 5] >= .3)]
    out[arm + '_img'] = img; out[arm + '_box'] = rows[:, 1:5] * k
    out[arm + '_unlisted_strength'] = np.array([(~m.reshape(-1)[sn['pos']] & (sn['off'] >= lo) & (sn['off'] <= hi)).sum() for lo, hi in M.STRENGTH])
g = json.loads(T.GT.read_text(encoding='utf-8')); fid = [im['id'] for im in g['images'] if im['file_name'] == NAME][0]
gtb = np.array([an['bbox'] for an in g['annotations'] if an['image_id'] == fid], float); gtb[:, 2:] += gtb[:, :2]
out['gt'] = gtb * k; out['clean'] = N4.demosaic(bay)
(R / 'teaser').mkdir(exist_ok=True); np.savez_compressed(R / 'teaser' / 'teaser.npz', **out)
print('size', hc, wc, 'gt', np.round(out['gt']).astype(int).tolist())
for arm in maps: print(arm, 'boxes', len(out[arm + '_box']), 'unlisted w/m/s', out[arm + '_unlisted_strength'].tolist())
