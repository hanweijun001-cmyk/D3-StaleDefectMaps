"""D3 E0-AP: does online map refresh recover the detector accuracy lost to a stale map?

UAVDT test (yolo_v2, 1,667 frames, 20 sequences). Per (sequence, setting) one fixed sensor (e0_refresh.make_sensor),
the same for the refresh stream and the test frames. Refreshed map = listed map + sites flagged by
e0_refresh.refresh_map on the first k = 20 stream frames (noisy RAW, cross score, tau = 0.09 chosen on train
sequences). Test frames are noise-free, as in G2/G3. Detectors: runs/e1/uavdt/R0 (clean) and R4 (defect-robust).
Arms: A1 none | A3 DPC stale map | A3r DPC refreshed | A3o DPC true map (oracle) | A4 R4 no DPC |
      A7 R4 + DPC stale | A7r R4 + DPC refreshed.  Clean: A0 (R0), A4_clean (R4).
Output: runs/e0/ap/<setting>.npz (detections per arm, refresh stats).  Scoring: e0_score.py.
Usage: python e0_eval.py [--limit N]
"""
import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import e0_refresh as E
from eval_g2 import dpc, read_frame

DS = Path(os.environ.get('D3_UAVDT_YOLO', 'data/UAVDT/yolo_v2'))
RUNS = Path(__file__).resolve().parent.parent / 'runs'
SMOKE = os.environ.get('E0_SMOKE') == '1'  # smoke: R0 checkpoint stands in for both detectors
OUT = RUNS / 'e0' / ('ap_smoke' if SMOKE else 'ap')
SETTINGS = [('dots_0.1', 0.6, h) for h in E.HOT_TYPES] + [('dots_1', 0.6, h) for h in E.HOT_TYPES] + \
           [('dots_0.1', 0.3, 'stuck'), ('dots_1', 0.3, 'stuck')]
K_REF, TAU = 20, 0.09
ARMS = ('A1', 'A3', 'A3r', 'A3o', 'A4', 'A7', 'A7r')
CLEAN = {'A0': 'R0', 'A4_clean': 'R4'}
TOPK = 100  # per image and category: COCOeval maxDets 100 never looks further


def tag(c, s, h):
    return f'{c}_s{s:g}_{h}'


def sensor_seed(seq, c, s, h):
    return np.random.SeedSequence([int(seq[1:]), E.CONDITIONS.index(c), int(s * 10), list(E.HOT_TYPES).index(h), 20261208])


def build(seq, c, s, h):
    """Fixed sensor + refreshed map for one test sequence (CPU)."""
    rs, rn = (np.random.default_rng(x) for x in sensor_seed(seq, c, s, h).spawn(2))
    paths, _ = E.stream_paths(seq)
    hh, ww = E.bayer_frame(paths[0]).shape
    sn = E.make_sensor(hh, ww, c, s, h, rs)
    found = E.refresh_map(E.stream_residuals(paths[:K_REF], sn, rn), sn['listed'], K_REF, TAU)
    sn['found'] = found
    sn['stats'] = dict(seq=seq, n_listed=int(sn['listed'].sum()), n_unlisted=int(sn['ageing'].sum()),
                       tp=int((found & sn['ageing']).sum()), fp=int((found & ~sn['ageing']).sum()))
    return (seq, c, s, h), sn


def test_images():
    paths = sorted((DS / 'images' / 'test').glob('*.jpg'))
    ign = json.loads((DS / 'ignore_test.json').read_text(encoding='utf-8'))
    return paths, ign


def ignore_mask(regions, h, w):
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in regions:
        m[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = True
    return m


def keep(boxes, m):
    """Drop boxes (x1,y1,x2,y2 native) whose area lies >= 50% in ignore regions (IVC rule)."""
    if m is None or not len(boxes):
        return np.ones(len(boxes), bool)
    ii = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    x1, y1, x2, y2 = [np.clip(np.round(boxes[:, i]).astype(int), 0, (m.shape[1], m.shape[0])[i % 2]) for i in range(4)]
    inside = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    area = np.maximum((x2 - x1) * (y2 - y1), 1)
    return inside / area < 0.5


class Engine:
    def __init__(self):
        import torch
        import torchvision
        from ultralytics import YOLO
        from ultralytics.utils import checks
        from ultralytics.utils.nms import non_max_suppression
        from d3_front import bayer_from_rgb
        checks.AUTOINSTALL = False
        checks.ONLINE = False
        cpu_nms = torchvision.ops.nms
        torchvision.ops.nms = lambda b, s, t: cpu_nms(b.cpu(), s.cpu(), t).to(b.device)
        self.torch, self.nms, self.bayer_from_rgb = torch, non_max_suppression, bayer_from_rgb
        self.device = torch.device('cuda:0')
        self.models = {r: YOLO(str(RUNS / 'e1' / 'uavdt' / ('R0' if SMOKE else r) / 'weights' / 'last.pt')).model.to(self.device).float().eval()
                       for r in ('R0', 'R4')}

    def tensor(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255

    def predict(self, run, x, fr, bayer=None):
        """Returns (n, 6) native boxes x1 y1 x2 y2 score cls, top-100 per class."""
        model = self.models[run]
        front = model.raw_front
        front.eval_bayer = None if bayer is None else self.torch.from_numpy(bayer)[None, None].to(self.device)
        try:
            p = self.nms(model(x), conf_thres=.001, iou_thres=.7, max_det=3000, nc=3, agnostic=False,
                         multi_label=False)[0].cpu().numpy()
        finally:
            front.eval_bayer = None
        p[:, [0, 2]] = (p[:, [0, 2]].clip(0, fr.wc) / fr.r).clip(0, fr.w)
        p[:, [1, 3]] = (p[:, [1, 3]].clip(0, fr.hc) / fr.r).clip(0, fr.h)
        p = p[(p[:, 2] > p[:, 0]) & (p[:, 3] > p[:, 1])]
        out = [q[np.argsort(-q[:, 4])[:TOPK]] for c in range(3) if len(q := p[p[:, 5] == c])]
        return np.concatenate(out) if out else np.zeros((0, 6), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=OUT / 'eval.log', level=logging.INFO, format='%(asctime)s %(message)s')
    paths, ign = test_images()
    if a.limit:
        paths = paths[:a.limit]
    seqs = sorted({p.name.split('_')[0] for p in paths})
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        sensors = dict(pool.map(build, *zip(*[(q, *st) for st in SETTINGS for q in seqs])))
    logging.info('sensors + refresh %d in %.0fs', len(sensors), time.time() - t0)
    engine = Engine()
    torch = engine.torch
    names = [p.name for p in paths]
    with torch.inference_mode():
        # Clean pass, kept in the first file with the image list.
        det = {arm: [] for arm in CLEAN}
        for i, p in enumerate(paths):
            fr = read_frame(p)
            x = engine.tensor(fr.bgr)
            m = ignore_mask(ign.get(p.name, []), fr.h, fr.w) if ign.get(p.name) else None
            for arm, run in CLEAN.items():
                b = engine.predict(run, x, fr)
                det[arm].append(np.c_[np.full(len(b), i), b][keep(b, m)])
        np.savez_compressed(OUT / 'clean.npz', names=np.array(names), **{k: np.concatenate(v) for k, v in det.items()})
        logging.info('clean done %.0fs', time.time() - t0)
        for st in SETTINGS:
            target = OUT / f'{tag(*st)}.npz'
            if target.exists():
                continue
            det = {arm: [] for arm in ARMS}
            for i, p in enumerate(paths):
                seq = p.name.split('_')[0]
                sn = sensors[(seq, *st)]
                fr = read_frame(p)
                x = engine.tensor(fr.bgr)
                m = ignore_mask(ign.get(p.name, []), fr.h, fr.w) if ign.get(p.name) else None
                full = engine.bayer_from_rgb(x)[0, 0].cpu().numpy()
                hc, wc = fr.hc, fr.wc
                if sn['listed'].shape != (hc, wc):
                    raise ValueError((p.name, sn['listed'].shape, hc, wc))
                defect = full.copy()
                defect[:hc, :wc] = E.apply_sensor(full[:hc, :wc], sn)

                def fix(mask):
                    o = defect.copy()
                    o[:hc, :wc] = dpc(defect[:hc, :wc], mask.astype(np.uint8))
                    return o
                stale, refr, orac = fix(sn['listed']), fix(sn['listed'] | sn['found']), fix(sn['listed'] | sn['ageing'])
                feeds = dict(A1=('R0', defect), A3=('R0', stale), A3r=('R0', refr), A3o=('R0', orac),
                             A4=('R4', defect), A7=('R4', stale), A7r=('R4', refr))
                for arm, (run, bay) in feeds.items():
                    b = engine.predict(run, x, fr, bay)
                    det[arm].append(np.c_[np.full(len(b), i), b][keep(b, m)])
                if i % 200 == 0:
                    logging.info('%s %d/%d %.0fs', target.name, i, len(paths), time.time() - t0)
            stats = [sensors[(q, *st)]['stats'] for q in seqs]
            np.savez_compressed(target, stats=json.dumps(stats), **{k: np.concatenate(v) for k, v in det.items()})
            logging.info('saved %s %.0fs', target.name, time.time() - t0)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
