"""D3 E3 on SeaDronesSee: same test as e3_missing.py (UAVDT), second dataset.
Test split 1,780 images (data/sds1280, long side 1280; detector input 640), detector runs/e1/sds/R0 (seed 42, 5 classes).
One fixed sensor per video group (8 groups, sds_test_groups.json); scoring in native pixels
against the IVC COCO file (sds/data/gt/test.json), AP_small = native area < 32^2; bootstrap over the 8 video groups.
Usage: python e3_sds.py eval [N]  -> runs/e3_sds/det.npz ;  python e3_sds.py score -> runs/e3_sds/e3_results.md
"""
import os
import contextlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ci_g2
import e0_eval as V
import e0_score as S
import e3_missing as M
from eval_g2 import dpc, read_frame

DATA = V.RUNS.parent / 'data' / 'sds1280'
OUT = V.RUNS / 'e3_sds'
GT = Path(os.environ.get('D3_SDS_GT', 'data/sds/gt/test.json'))
GROUPS = json.loads((Path(__file__).resolve().parent / 'sds_test_groups.json').read_text(encoding='utf-8'))
GLIST = sorted(set(GROUPS.values()))
NC = 5


class Eng(V.Engine):
    def __init__(self):
        import torch, torchvision
        from ultralytics import YOLO
        from ultralytics.utils import checks
        from ultralytics.utils.nms import non_max_suppression
        from d3_front import bayer_from_rgb
        checks.AUTOINSTALL = False; checks.ONLINE = False
        cpu_nms = torchvision.ops.nms
        torchvision.ops.nms = lambda b, s, t: cpu_nms(b.cpu(), s.cpu(), t).to(b.device)
        self.torch, self.nms, self.bayer_from_rgb = torch, non_max_suppression, bayer_from_rgb
        self.device = torch.device('cuda:0')
        self.models = {'R0': YOLO(str(V.RUNS / 'e1' / 'sds' / 'R0' / 'weights' / 'last.pt')).model.to(self.device).float().eval()}

    def run(self, x, fr, bayer=None):
        model = self.models['R0']; front = model.raw_front
        front.eval_bayer = None if bayer is None else self.torch.from_numpy(bayer)[None, None].to(self.device)
        try:
            p = self.nms(model(x), conf_thres=.001, iou_thres=.7, max_det=3000, nc=NC, agnostic=False, multi_label=False)[0].cpu().numpy()
        finally:
            front.eval_bayer = None
        p[:, [0, 2]] = (p[:, [0, 2]].clip(0, fr.wc) / fr.r).clip(0, fr.w)
        p[:, [1, 3]] = (p[:, [1, 3]].clip(0, fr.hc) / fr.r).clip(0, fr.h)
        p = p[(p[:, 2] > p[:, 0]) & (p[:, 3] > p[:, 1])]
        out = [q[np.argsort(-q[:, 4], kind='stable')[:100]] for c in range(NC) if len(q := p[p[:, 5] == c])]
        return np.concatenate(out) if out else np.zeros((0, 6), np.float32)


def evaluate():
    sizes = json.loads((DATA / 'sizes.json').read_text(encoding='utf-8'))
    names = sorted((p.name for p in (DATA / 'images' / 'test').glob('*.jpg')), key=lambda n: int(n[:-4]))
    smoke = len(sys.argv) > 2
    if smoke:
        names = names[::len(names) // int(sys.argv[2])][:int(sys.argv[2])]
    (OUT / ('smoke' if smoke else '')).mkdir(parents=True, exist_ok=True)
    eng = Eng(); t0 = time.time(); sensors = {}
    det = {k: [] for k in ['clean'] + [M.key(d, r, a) for d in M.DENS for r in M.SEEDS for a in M.ARMS]}
    with eng.torch.inference_mode():
        for i, n in enumerate(names):
            fr = read_frame(DATA / 'images' / 'test' / n); x = eng.tensor(fr.bgr)
            sc = sizes[f'test/{n}'][1] / fr.w  # 1280-copy pixels -> native pixels
            add = lambda k, b: det[k].append(np.c_[np.full(len(b), i), b[:, :4] * sc, b[:, 4:]])
            add('clean', eng.run(x, fr))
            full = eng.bayer_from_rgb(x)[0, 0].cpu().numpy(); hc, wc = fr.hc, fr.wc
            g = 'S%04d' % (9000 + GLIST.index(GROUPS[n]))  # M.sensor reads the digits as the seed
            for d in M.DENS:
                for r in M.SEEDS:
                    if (g, hc, wc, d, r) not in sensors:
                        sensors[(g, hc, wc, d, r)] = M.sensor(g, hc, wc, d, r)
                    sn = sensors[(g, hc, wc, d, r)]
                    defect = full.copy(); crop = defect[:hc, :wc].reshape(-1)
                    crop[sn['pos']] = np.minimum(1, crop[sn['pos']] + sn['off']); defect[:hc, :wc] = crop.reshape(hc, wc)
                    for a in M.ARMS:
                        bay = defect
                        if a != 'none':
                            bay = defect.copy(); bay[:hc, :wc] = dpc(defect[:hc, :wc], sn['maps'][a].astype(np.uint8))
                        add(M.key(d, r, a), eng.run(x, fr, bay))
            if i % 100 == 0:
                print(f'{i}/{len(names)} {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(OUT / ('smoke/det.npz' if smoke else 'det.npz'), names=np.array(names),
                        **{k: np.concatenate(v) for k, v in det.items()})
    print('done', time.time() - t0, 'sensor shapes', sorted({k[1:3] for k in sensors}))


def gt_and_weights(names):
    from pycocotools.coco import COCO
    g = json.loads(GT.read_text(encoding='utf-8'))
    new = {n: i + 1 for i, n in enumerate(names)}; old = {im['id']: new[im['file_name']] for im in g['images'] if im['file_name'] in new}
    images = sorted([dict(im, id=old[im['id']]) for im in g['images'] if im['id'] in old], key=lambda im: im['id'])
    anns = [dict(a, image_id=old[a['image_id']]) for a in g['annotations'] if a['image_id'] in old]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(); coco.dataset = dict(images=images, annotations=anns, categories=g['categories']); coco.createIndex()
    gi = np.array([GLIST.index(GROUPS[n]) for n in names]); rng = np.random.default_rng(ci_g2.BOOTSTRAP_SEED)
    draws = np.stack([np.bincount(rng.integers(len(GLIST), size=len(GLIST)), minlength=len(GLIST)) for _ in range(ci_g2.RESAMPLES)])
    return coco, np.vstack((np.ones(len(names), np.int64), draws[:, gi]))


_C = {}


def job(k):
    if not _C:
        z = np.load(OUT / 'det.npz'); _C['z'] = z
        _C['coco'], _C['w'] = gt_and_weights([str(n) for n in z['names']])
    p = [dict(image_id=int(i) + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
         for i, x1, y1, x2, y2, s, c in _C['z'][k]]
    return k, ci_g2.score(_C['coco'], p, _C['w'])


def score():
    keys = [k for k in np.load(OUT / 'det.npz').files if k != 'names']
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, keys))
    np.savez_compressed(OUT / 'scores.npz', **res)
    L = ['# E3 on SeaDronesSee: which missing defects cost AP? 1,780 test images, 8 video groups, R0 seed 42', '',
         'Points; mean over 3 sensor seeds; 95% paired bootstrap over video groups (2,000 draws). Map misses 1/3 of the true sites.', '']
    for col, mname in ((1, 'AP_small'), (0, 'AP')):
        L += [f'## {mname}', '', f"Clean {res['clean'][0, col]:.2f}", '',
              '| density | none | all | miss_strong | miss_rand | miss_weak | weak - strong | all - rand | rand - strong | per seed weak - strong |',
              '|' + ' --- |' * 10]
        for d in M.DENS:
            g = lambda a: np.mean([res[M.key(d, r, a)][:, col] for r in M.SEEDS], 0)
            per = ' / '.join(f"{res[M.key(d, r, 'miss_weak')][0, col] - res[M.key(d, r, 'miss_strong')][0, col]:+.2f}" for r in M.SEEDS)
            L.append(f'| {d * 100:g}% | ' + ' | '.join(f'{g(a)[0]:.2f}' for a in M.ARMS) + ' | ' +
                     ' | '.join(S.fmt(g(x) - g(y)) for x, y in (('miss_weak', 'miss_strong'), ('all', 'miss_rand'), ('miss_rand', 'miss_strong'))) + f' | {per} |')
        L.append('')
    (OUT / 'e3_results.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    {'eval': evaluate, 'score': score}[sys.argv[1]]()
