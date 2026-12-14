"""D3: online map refresh on SeaDronesSee. Second dataset for E0's refresh result.
Per video group (8) and (density, seed): the E3 sensor (e3_missing.sensor; random positions, strength thirds weak/mid/saturated).
Stale map = true set minus a random third (E3 'miss_rand'). Refresh = E0 rule unchanged (e0_refresh: first k = 20 test images of
the group in frame order, 15 video frames apart, noisy RAW, cross score, tau = 0.09 set on UAVDT train sequences).
Evaluation on the remaining 1,620 images. Arms: none | stale | refreshed | all (true map); clean once. Detector runs/e1/sds/R0.
Usage: python e3_sds_refresh.py eval [N] ; python e3_sds_refresh.py score -> runs/e3_sds_refresh/results.md
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import e0_refresh as E
import e0_score as S
import e3_missing as M
import e3_sds as T
from eval_g2 import dpc, read_frame

OUT = T.V.RUNS / 'e3_sds_refresh'
ARMS = ('none', 'stale', 'refreshed', 'all')
K_REF, TAU = 20, 0.09


def split():
    names = sorted((p.name for p in (T.DATA / 'images' / 'test').glob('*.jpg')), key=lambda n: int(n[:-4]))
    stream, test = {}, []
    for n in names:
        g = T.GROUPS[n]; s = stream.setdefault(g, [])
        (s.append(n) if len(s) < K_REF else test.append(n))
    return stream, test


def build(g, d, r):
    sid = 'S%04d' % (9000 + T.GLIST.index(g)); stream, _ = split()
    paths = [T.DATA / 'images' / 'test' / n for n in stream[g]]
    hc, wc = E.bayer_frame(paths[0]).shape
    sn = M.sensor(sid, hc, wc, d, r); stale = sn['maps']['miss_rand']
    miss = sn['maps']['all'] & ~stale; off = np.zeros(hc * wc, np.float32); off[sn['pos']] = sn['off']
    e0sn = dict(listed=stale, listed_val=np.ones(int(stale.sum()), np.float32), ageing=miss, offset=off.reshape(hc, wc)[miss])
    rng = np.random.default_rng(np.random.SeedSequence([T.GLIST.index(g), M.DENS.index(d), r, 7]))
    found = E.refresh_map(E.stream_residuals(paths, e0sn, rng), stale, K_REF, TAU)
    strength = off.reshape(hc, wc)
    cls = lambda m: [int((m & (strength >= lo) & (strength <= hi)).sum()) for lo, hi in M.STRENGTH]
    st = dict(group=g, d=d, r=r, missing_by_class=cls(miss), found_by_class=cls(found & miss), fp=int((found & ~sn['maps']['all']).sum()),
              found_already_listed_true=int((found & stale).sum()))
    return (g, d, r), dict(sn=sn, refreshed=stale | found, stats=st)


def evaluate():
    stream, test = split(); smoke = len(sys.argv) > 2
    if smoke:
        test = test[::len(test) // int(sys.argv[2])][:int(sys.argv[2])]
    (OUT / ('smoke' if smoke else '')).mkdir(parents=True, exist_ok=True); t0 = time.time()
    with ProcessPoolExecutor(6) as pool:
        S_ = dict(pool.map(build, *zip(*[(g, d, r) for g in T.GLIST for d in M.DENS for r in M.SEEDS])))
    print('refresh built', round(time.time() - t0), 's', flush=True)
    sizes = json.loads((T.DATA / 'sizes.json').read_text(encoding='utf-8'))
    eng = T.Eng(); det = {k: [] for k in ['clean'] + [M.key(d, r, a) for d in M.DENS for r in M.SEEDS for a in ARMS]}
    with eng.torch.inference_mode():
        for i, n in enumerate(test):
            fr = read_frame(T.DATA / 'images' / 'test' / n); x = eng.tensor(fr.bgr); sc = sizes[f'test/{n}'][1] / fr.w
            add = lambda k, b: det[k].append(np.c_[np.full(len(b), i), b[:, :4] * sc, b[:, 4:]])
            add('clean', eng.run(x, fr))
            full = eng.bayer_from_rgb(x)[0, 0].cpu().numpy(); hc, wc = fr.hc, fr.wc
            for d in M.DENS:
                for r in M.SEEDS:
                    s = S_[(T.GROUPS[n], d, r)]; sn = s['sn']
                    if sn['maps']['all'].shape != (hc, wc):
                        raise ValueError((n, hc, wc))
                    defect = full.copy(); crop = defect[:hc, :wc].reshape(-1)
                    crop[sn['pos']] = np.minimum(1, crop[sn['pos']] + sn['off']); defect[:hc, :wc] = crop.reshape(hc, wc)
                    masks = dict(stale=sn['maps']['miss_rand'], refreshed=s['refreshed'], all=sn['maps']['all'])
                    for a in ARMS:
                        bay = defect
                        if a != 'none':
                            bay = defect.copy(); bay[:hc, :wc] = dpc(defect[:hc, :wc], masks[a].astype(np.uint8))
                        add(M.key(d, r, a), eng.run(x, fr, bay))
            if i % 100 == 0:
                print(f'{i}/{len(test)} {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(OUT / ('smoke/det.npz' if smoke else 'det.npz'), names=np.array(test),
                        stats=json.dumps([v['stats'] for v in S_.values()]), **{k: np.concatenate(v) for k, v in det.items()})
    print('done', round(time.time() - t0))


def job(k):
    T.OUT = OUT  # set inside each worker: spawned processes re-import e3_sds
    return T.job(k)


def score():
    T.OUT = OUT  # e3_sds.job reads OUT / det.npz
    z = np.load(OUT / 'det.npz'); keys = [k for k in z.files if k not in ('names', 'stats')]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, keys))
    np.savez_compressed(OUT / 'scores.npz', **res)
    st = json.loads(str(z['stats']))
    L = ['# Map refresh on SeaDronesSee: 1,620 test images after the 20-image refresh window of each of 8 videos, R0 seed 42', '',
         'Stale map misses a random third of the true defects. Refresh rule and tau = 0.09 unchanged from UAVDT (E0).',
         'Points; mean over 3 sensor seeds; 95% paired bootstrap over video groups (2,000 draws).', '', '## Refresh found (summed over 8 videos and 3 seeds)', '',
         '| density | missing weak / mid / saturated | found weak / mid / saturated | false flags |', '| --- | --- | --- | --- |']
    for d in M.DENS:
        x = [s for s in st if s['d'] == d]; sm = lambda k: np.sum([s[k] for s in x], 0)
        L.append(f"| {d * 100:g}% | {' / '.join(map(str, sm('missing_by_class')))} | {' / '.join(map(str, sm('found_by_class')))} | {int(sm('fp'))} |")
    for col, mname in ((1, 'AP_small'), (0, 'AP')):
        L += ['', f'## {mname}', '', f"Clean {res['clean'][0, col]:.2f}", '',
              '| density | none | stale | refreshed | all | refreshed - stale | all - refreshed |', '|' + ' --- |' * 7]
        for d in M.DENS:
            g = lambda a: np.mean([res[M.key(d, r, a)][:, col] for r in M.SEEDS], 0)
            L.append(f'| {d * 100:g}% | ' + ' | '.join(f'{g(a)[0]:.2f}' for a in ARMS) + ' | ' +
                     ' | '.join(S.fmt(g(p) - g(q)) for p, q in (('refreshed', 'stale'), ('all', 'refreshed'))) + ' |')
    (OUT / 'results.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L).encode('ascii', 'replace').decode())


if __name__ == '__main__':
    {'eval': evaluate, 'score': score}[sys.argv[1]]()
