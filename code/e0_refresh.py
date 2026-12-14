"""D3 E0: online defect-map refresh from a RAW video stream.

Per UAVDT sequence: one fixed sensor = listed map M (IVC generate_mask) + unlisted ageing hot pixels N
(|N| = s/(1-s)|M|, same positions in every frame). Frames: sRGB -> linear -> RGGB Bayer (640 px wide, as the
detector input) + Poisson-Gaussian noise, defects applied on the Bayer plane.
Estimator (per frame): DPC on M, then residual r = pixel - median of its 8 same-colour neighbours at distance 2.
Score of a Bayer site after k frames = q-quantile of r over the k frames (q = 0.2: the site must stand above its
neighbours in about 80% of frames). Flag = score > tau, site not in M.
Output: per (sequence, condition, s, hot type) the TP / FP counts over a tau grid for k in K -> runs/e0/counts.npz.
Usage: python e0_refresh.py [--workers 6] [--seqs M0203,...]
"""
import os
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from defects import condition_spec, generate_mask
from eval_g2 import dpc

ROOT = Path(os.environ.get('D3_UAVDT_ROOT', 'data/UAVDT'))
FRAMES = ROOT / 'extracted' / 'UAV-benchmark-M'
OUT = Path(__file__).resolve().parent.parent / 'runs' / 'e0'
CONDITIONS = ('dots_0.1', 'dots_1')
STALENESS = (0.3, 0.6)
HOT_TYPES = {'stuck': (1.0, 1.0), 'partial': (0.1, 0.5), 'weak': (0.02, 0.1)}  # added linear offset range
K = (5, 10, 20, 50)
TAU = np.round(np.arange(0.002, 0.302, 0.002), 3)
Q = 0.2
NOISE = (2e-3, 2e-5)  # variance = a * x + b (linear units)
OFFS = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx]
OFFS1 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
SCORES = ('plain', 'cross')  # cross = r minus median r of the 8 adjacent (mostly other-colour) sites


def split_of():
    m = {}
    for split in ('train', 'val', 'test'):
        for p in (ROOT / 'yolo' / 'images' / split).iterdir():
            m[p.name.split('_')[0]] = split
    return m


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def bayer_frame(path):
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    r = 640 / max(h, w)
    bgr = cv2.resize(bgr, (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)
    hc, wc = bgr.shape[0] - bgr.shape[0] % 2, bgr.shape[1] - bgr.shape[1] % 2
    lin = srgb_to_linear(bgr[:hc, :wc, ::-1].astype(np.float32) / 255)
    b = lin[..., 1].copy()  # G everywhere, then R / B sites
    b[0::2, 0::2] = lin[0::2, 0::2, 0]
    b[1::2, 1::2] = lin[1::2, 1::2, 2]
    return b


def neigh_median(b, offs):
    p = np.pad(b, 2, mode='reflect')  # reflect by 2 keeps CFA parity
    h, w = b.shape
    return np.median(np.stack([p[2 + dy:2 + dy + h, 2 + dx:2 + dx + w] for dy, dx in offs]), axis=0)


def residual(b):
    r = b - neigh_median(b, OFFS)
    return np.stack([r, r - neigh_median(r, OFFS1)])


def stream_paths(seq):
    paths = sorted((FRAMES / seq).glob('img*.jpg'))
    stride = max(1, min(10, (len(paths) - 1) // max(K)))
    return paths[:stride * max(K):stride], stride


def make_sensor(h, w, cond, s, hot_type, rng):
    """Fixed sensor: listed map M with its dead/hot values, unlisted ageing hot pixels N with linear offsets."""
    listed, values, _ = generate_mask(h, w, *condition_spec(cond), rng)
    listed = listed.astype(bool)
    count = round(s / (1 - s) * int(listed.sum()))
    ageing = np.zeros(h * w, bool)
    ageing[rng.choice(np.flatnonzero(~listed.ravel()), size=count, replace=False)] = True
    lo, hi = HOT_TYPES[hot_type]
    return dict(listed=listed, listed_val=(values[listed] >= 128).astype(np.float32),
                ageing=ageing.reshape(h, w), offset=rng.uniform(lo, hi, size=count).astype(np.float32))


def apply_sensor(b, sn):
    b = b.copy()
    b[sn['ageing']] = np.minimum(1, b[sn['ageing']] + sn['offset'])
    b[sn['listed']] = sn['listed_val']
    return b


def stream_residuals(paths, sn, rng):
    res = np.empty((len(SCORES), len(paths), *sn['listed'].shape), np.float32)
    for i, p in enumerate(paths):
        b = bayer_frame(p)
        b = np.clip(b + np.sqrt(NOISE[0] * b + NOISE[1]) * rng.standard_normal(b.shape, dtype=np.float32), 0, 1)
        res[:, i] = residual(dpc(apply_sensor(b, sn), sn['listed'].astype(np.uint8)))
    return res


def refresh_map(res, listed, k=20, tau=0.09, score=1):
    """Online refresh: sites whose cross score after k frames exceeds tau, not already listed."""
    return (np.quantile(res[score, :k], Q, axis=0) > tau) & ~listed


def job(seq, cond, s, hot_type, seed):
    paths, stride = stream_paths(seq)
    rng = np.random.default_rng(seed)
    h, w = bayer_frame(paths[0]).shape
    sn = make_sensor(h, w, cond, s, hot_type, rng)
    listed, ageing = sn['listed'], sn['ageing']
    res = stream_residuals(paths, sn, rng)
    neg = ~listed & ~ageing
    tp, fp = (np.zeros((len(SCORES), len(K), len(TAU)), np.int64) for _ in range(2))
    for a in range(len(SCORES)):
        for j, k in enumerate(K):
            score = np.quantile(res[a, :k], Q, axis=0)
            tp[a, j] = (score[ageing][:, None] > TAU).sum(0)
            fp[a, j] = (score[neg][:, None] > TAU).sum(0)
    return dict(seq=seq, cond=cond, s=s, hot=hot_type, n_listed=int(listed.sum()), n_unlisted=int(ageing.sum()),
                n_neg=int(neg.sum()), stride=stride, tp=tp, fp=fp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seqs', default='')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split = split_of()
    seqs = args.seqs.split(',') if args.seqs else sorted(split)
    jobs = [(q, c, s, t) for q in seqs for c in CONDITIONS for s in STALENESS for t in HOT_TYPES]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(job, *j, 20261208 + i) for i, j in enumerate(jobs)]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            r['split'] = split[r['seq']]
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    tag = 'counts' if not args.seqs else 'counts_smoke'
    np.savez(OUT / f'{tag}.npz', tp=np.stack([r['tp'] for r in rows]), fp=np.stack([r['fp'] for r in rows]),
             tau=TAU, k=np.array(K),
             meta=json.dumps([{k: v for k, v in r.items() if k not in ('tp', 'fp')} for r in rows]))
    print('saved', OUT / f'{tag}.npz')


if __name__ == '__main__':
    main()
