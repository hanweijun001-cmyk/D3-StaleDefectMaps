"""D3 E4: defects injected at NATIVE resolution, then demosaiced and resized to the detector input.
Scale check: in E3 defects sit on a 640-px mosaic.
Here: native sRGB -> linear -> RGGB mosaic at native size (UAVDT 1024x540, SeaDronesSee 3840x2160 / 1920x1080) -> hot pixels
(e3_missing.sensor at native size, same density = same fraction of sites) -> DPC with the arm's map -> bilinear demosaic ->
sRGB -> resize to 640 (INTER_AREA) -> detector (its own fixed front-end, identical for every arm, including clean).
Arms: clean | none | all | miss_strong | miss_rand (= stale) | miss_weak | refreshed (20-frame refresh at native size, tau 0.09).
Densities 0.03%, 0.25%; 3 sensor seeds. UAVDT: 1,309 later test frames. SeaDronesSee: every 6th of the 1,620 post-window images (270; native 3840x2160 is slow).
Usage: python e4_native.py uavdt|sds eval [N] ; python e4_native.py uavdt|sds score
"""
import os
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import ci_g2
import e0_eval as V
import e0_refresh as E
import e0_score as S
import e3_missing as M
import e3_sds as T
import e3_sds_refresh as TR
from e0_score_later import subset
from eval_g2 import Frame, dpc

DS = sys.argv[1]
OUT = V.RUNS / f'e4_native_{DS}'
DENS = (0.0003, 0.0025)
ARMS = ('none', 'all', 'miss_strong', 'miss_rand', 'miss_weak', 'refreshed')
SDS_NATIVE = Path(os.environ.get('D3_SDS_NATIVE', 'data/sds/images/test'))
KR = cv2.getGaussianKernel(3, 0)  # unused placeholder to keep cv2 import explicit
K_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
K_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def to_bayer(bgr):
    h, w = bgr.shape[:2]; bgr = bgr[:h - h % 2, :w - w % 2]
    lin = E.srgb_to_linear(bgr[..., ::-1].astype(np.float32) / 255)
    b = lin[..., 1].copy(); b[0::2, 0::2] = lin[0::2, 0::2, 0]; b[1::2, 1::2] = lin[1::2, 1::2, 2]
    return b


def demosaic(b):
    h, w = b.shape; m = np.zeros((3, h, w), np.float32)
    m[0, 0::2, 0::2] = 1; m[2, 1::2, 1::2] = 1; m[1] = 1 - m[0] - m[2]
    out = np.stack([cv2.filter2D(b * m[c], -1, K_G if c == 1 else K_RB, borderType=cv2.BORDER_REFLECT) for c in range(3)], -1)
    out = np.clip(out, 0, 1)
    srgb = np.where(out <= 0.0031308, 12.92 * out, 1.055 * np.power(out, 1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]  # BGR


def frame(bgr_native):
    h, w = bgr_native.shape[:2]; r = 640 / max(h, w); hr, wr = round(h * r), round(w * r)
    small = cv2.resize(bgr_native, (wr, hr), interpolation=cv2.INTER_AREA)
    hc, wc = hr - hr % 2, wr - wr % 2
    pad = cv2.copyMakeBorder(small[:hc, :wc], 0, (-hc) % 32, 0, (-wc) % 32, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return Frame(pad, h, w, hc, wc, r, hr - hc, wr - wc)


def inject(b, sn):
    x = b.reshape(-1).copy(); x[sn['pos']] = np.minimum(1, x[sn['pos']] + sn['off']); return x.reshape(b.shape)


def setup():
    if DS == 'uavdt':
        _, names = subset(); seqs = sorted({n.split('_')[0] for n in names})
        streams = {q: E.stream_paths(q)[0][:20] for q in seqs}
        group = {n: n.split('_')[0] for n in names}; path = lambda n: V.DS / 'images' / 'test' / n
        sid = lambda g: g
    else:
        stream, test = TR.split(); names = test[::6]
        streams = {g: [SDS_NATIVE / n for n in v] for g, v in stream.items()}
        group = {n: T.GROUPS[n] for n in names}; path = lambda n: SDS_NATIVE / n
        sid = lambda g: 'S%04d' % (9000 + T.GLIST.index(g))
    return names, streams, group, path, sid


def build(g, d, r):
    names, streams, group, path, sid = setup()
    paths = streams[g]; b0 = to_bayer(read(paths[0])); h, w = b0.shape
    sn = M.sensor(sid(g), h, w, d, r); stale = sn['maps']['miss_rand']; miss = sn['maps']['all'] & ~stale
    off = np.zeros(h * w, np.float32); off[sn['pos']] = sn['off']; off = off.reshape(h, w)
    rng = np.random.default_rng(np.random.SeedSequence([len(g), M.DENS.index(d), r, 11]))
    acc = np.empty((len(paths), h, w), np.float32)
    for i, p in enumerate(paths):
        b = to_bayer(read(p)); b = np.clip(b + np.sqrt(E.NOISE[0] * b + E.NOISE[1]) * rng.standard_normal(b.shape, dtype=np.float32), 0, 1)
        acc[i] = E.residual(dpc(inject(b, sn), stale.astype(np.uint8)))[1]
    found = (np.quantile(acc, E.Q, axis=0) > 0.09) & ~stale
    cls = lambda m: [int((m & (off >= lo) & (off <= hi)).sum()) for lo, hi in M.STRENGTH]
    st = dict(group=g, d=d, r=r, shape=[h, w], missing_by_class=cls(miss), found_by_class=cls(found & miss), fp=int((found & ~sn['maps']['all']).sum()))
    maps = dict(sn['maps']); maps['refreshed'] = stale | found
    return (g, d, r), dict(pos=sn['pos'], off=sn['off'], maps=maps, stats=st)


def evaluate():
    V.TOPK = 10 ** 9
    names, streams, group, path, sid = setup(); smoke = len(sys.argv) > 3
    if smoke:
        names = names[::len(names) // int(sys.argv[3])][:int(sys.argv[3])]
    (OUT / ('smoke' if smoke else '')).mkdir(parents=True, exist_ok=True); t0 = time.time()
    gs = sorted({group[n] for n in names})
    with ProcessPoolExecutor(2 if DS == 'sds' else 6) as pool:
        SN = dict(pool.map(build, *zip(*[(g, d, r) for g in gs for d in DENS for r in M.SEEDS])))
    print('sensors + refresh', round(time.time() - t0), flush=True)
    eng = T.Eng() if DS == 'sds' else V.Engine()
    ign = json.loads((V.DS / 'ignore_test.json').read_text(encoding='utf-8')) if DS == 'uavdt' else {}
    det = {k: [] for k in ['clean'] + [M.key(d, r, a) for d in DENS for r in M.SEEDS for a in ARMS]}

    def run(bgr, n):
        fr = frame(bgr); x = eng.tensor(fr.bgr)
        if DS == 'sds':
            return eng.run(x, fr)
        m = V.ignore_mask(ign[n], fr.h, fr.w) if ign.get(n) else None
        return M.predict(eng, 'R0', x, fr, m)

    with eng.torch.inference_mode():
        for i, n in enumerate(names):
            b = to_bayer(read(path(n)))
            add = lambda k, x: det[k].append(np.c_[np.full(len(x), i), x])
            add('clean', run(demosaic(b), n))
            for d in DENS:
                for r in M.SEEDS:
                    s = SN[(group[n], d, r)]
                    if s['maps']['all'].shape != b.shape:
                        raise ValueError((n, b.shape))
                    bd = inject(b, s)
                    for a in ARMS:
                        bb = bd if a == 'none' else dpc(bd, s['maps'][a].astype(np.uint8))
                        add(M.key(d, r, a), run(demosaic(bb), n))
            if i % 50 == 0:
                print(f'{i}/{len(names)} {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(OUT / ('smoke/det.npz' if smoke else 'det.npz'), names=np.array(names),
                        stats=json.dumps([v['stats'] for v in SN.values()]), **{k: np.concatenate(v) for k, v in det.items()})
    print('done', round(time.time() - t0))


_C = {}


def job(k):
    if not _C:
        z = np.load(OUT / 'det.npz'); names = [str(n) for n in z['names']]; _C['z'] = z
        _C['coco'], _C['w'] = (S.gt_and_weights(names)[:2] if DS == 'uavdt' else T.gt_and_weights(names))
    p = [dict(image_id=int(i) + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
         for i, x1, y1, x2, y2, s, c in _C['z'][k]]
    return k, ci_g2.score(_C['coco'], p, _C['w'])


def score():
    z = np.load(OUT / 'det.npz'); keys = [k for k in z.files if k not in ('names', 'stats')]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, keys))
    np.savez_compressed(OUT / 'scores.npz', **res); st = json.loads(str(z['stats']))
    L = [f'# E4 native-resolution injection, {DS}: {len(z["names"])} images, defects at native size, R0 seed 42', '',
         'AP_small points, mean of 3 sensors, 95% paired bootstrap over videos (2,000 draws).', '',
         '| density | missing weak / mid / sat | refresh found weak / mid / sat | false flags |', '| --- | --- | --- | --- |']
    for d in DENS:
        x = [s for s in st if s['d'] == d]; sm = lambda k: np.sum([s[k] for s in x], 0)
        L.append(f"| {d * 100:g}% | {' / '.join(map(str, sm('missing_by_class')))} | {' / '.join(map(str, sm('found_by_class')))} | {int(sm('fp'))} |")
    L += ['', f"Clean AP_small {res['clean'][0, 1]:.2f}", '',
          '| density | none | all | miss_strong | miss_rand | miss_weak | refreshed | clean - none | weak - strong | weak - rand | refreshed - stale | all - refreshed |',
          '|' + ' --- |' * 12]
    for d in DENS:
        g = lambda a: np.mean([res[M.key(d, r, a)][:, 1] for r in M.SEEDS], 0)
        L.append(f'| {d * 100:g}% | ' + ' | '.join(f'{g(a)[0]:.2f}' for a in ARMS) + ' | ' + S.fmt(res['clean'][:, 1] - g('none')) + ' | ' +
                 ' | '.join(S.fmt(g(p) - g(q)) for p, q in (('miss_weak', 'miss_strong'), ('miss_weak', 'miss_rand'), ('refreshed', 'miss_rand'), ('all', 'refreshed'))) + ' |')
    (OUT / 'results.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L).encode('ascii', 'replace').decode())


if __name__ == '__main__':
    {'eval': evaluate, 'score': score}[sys.argv[2]]()
