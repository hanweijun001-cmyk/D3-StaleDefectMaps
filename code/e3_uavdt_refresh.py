"""D3: map refresh on UAVDT under the E3 protocol, so both datasets share one refresh table.
Per test sequence (20) and (density, seed): E3 sensor (e3_missing.sensor), stale map = E3 'miss_rand'. Refresh = E0 rule
(first k = 20 frames of the sequence video at the E0 stride, noisy RAW, cross score, tau = 0.09 from UAVDT train).
Evaluation on the 1,309 test frames after the refresh window. Arms: none | stale | refreshed | all; clean once. Detector R0 s42.
Usage: python e3_uavdt_refresh.py eval ; python e3_uavdt_refresh.py score -> runs/e3_uavdt_refresh/results.md
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import e0_eval as V
import e0_refresh as E
import e0_score as S
import e3_missing as M
import ci_g2
from e0_score_later import subset
from eval_g2 import dpc, read_frame

OUT = V.RUNS / 'e3_uavdt_refresh'
ARMS = ('none', 'stale', 'refreshed', 'all')


def build(seq, d, r):
    paths = E.stream_paths(seq)[0][:20]
    hc, wc = E.bayer_frame(paths[0]).shape
    sn = M.sensor(seq, hc, wc, d, r); stale = sn['maps']['miss_rand']
    miss = sn['maps']['all'] & ~stale; off = np.zeros(hc * wc, np.float32); off[sn['pos']] = sn['off']; off = off.reshape(hc, wc)
    e0sn = dict(listed=stale, listed_val=np.ones(int(stale.sum()), np.float32), ageing=miss, offset=off[miss])
    rng = np.random.default_rng(np.random.SeedSequence([int(seq[1:]), M.DENS.index(d), r, 7]))
    found = E.refresh_map(E.stream_residuals(paths, e0sn, rng), stale, 20, 0.09)
    cls = lambda m: [int((m & (off >= lo) & (off <= hi)).sum()) for lo, hi in M.STRENGTH]
    st = dict(group=seq, d=d, r=r, missing_by_class=cls(miss), found_by_class=cls(found & miss), fp=int((found & ~sn['maps']['all']).sum()))
    return (seq, d, r), dict(sn=sn, refreshed=stale | found, stats=st)


def evaluate():
    V.TOPK = 10 ** 9
    OUT.mkdir(parents=True, exist_ok=True)
    _, names = subset(); seqs = sorted({n.split('_')[0] for n in names}); t0 = time.time()
    with ProcessPoolExecutor(6) as pool:
        S_ = dict(pool.map(build, *zip(*[(q, d, r) for q in seqs for d in M.DENS for r in M.SEEDS])))
    print('refresh built', round(time.time() - t0), flush=True)
    ign = json.loads((V.DS / 'ignore_test.json').read_text(encoding='utf-8'))
    eng = V.Engine(); det = {k: [] for k in ['clean'] + [M.key(d, r, a) for d in M.DENS for r in M.SEEDS for a in ARMS]}
    with eng.torch.inference_mode():
        for i, n in enumerate(names):
            seq = n.split('_')[0]; fr = read_frame(V.DS / 'images' / 'test' / n); x = eng.tensor(fr.bgr)
            m = V.ignore_mask(ign[n], fr.h, fr.w) if ign.get(n) else None
            add = lambda k, b: det[k].append(np.c_[np.full(len(b), i), b])
            add('clean', M.predict(eng, 'R0', x, fr, m))
            full = eng.bayer_from_rgb(x)[0, 0].cpu().numpy(); hc, wc = fr.hc, fr.wc
            for d in M.DENS:
                for r in M.SEEDS:
                    s = S_[(seq, d, r)]; sn = s['sn']
                    defect = full.copy(); crop = defect[:hc, :wc].reshape(-1)
                    crop[sn['pos']] = np.minimum(1, crop[sn['pos']] + sn['off']); defect[:hc, :wc] = crop.reshape(hc, wc)
                    masks = dict(stale=sn['maps']['miss_rand'], refreshed=s['refreshed'], all=sn['maps']['all'])
                    for a in ARMS:
                        bay = defect
                        if a != 'none':
                            bay = defect.copy(); bay[:hc, :wc] = dpc(defect[:hc, :wc], masks[a].astype(np.uint8))
                        add(M.key(d, r, a), M.predict(eng, 'R0', x, fr, m, bay))
            if i % 100 == 0:
                print(f'{i}/{len(names)} {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(OUT / 'det.npz', names=np.array(names), stats=json.dumps([v['stats'] for v in S_.values()]),
                        **{k: np.concatenate(v) for k, v in det.items()})
    print('done', round(time.time() - t0))


_C = {}


def job(k):
    if not _C:
        z = np.load(OUT / 'det.npz'); _C['z'] = z
        _C['coco'], _C['w'], _ = S.gt_and_weights([str(n) for n in z['names']])
    p = [dict(image_id=int(i) + 1, category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
         for i, x1, y1, x2, y2, s, c in _C['z'][k]]
    return k, ci_g2.score(_C['coco'], p, _C['w'])


def score():
    z = np.load(OUT / 'det.npz'); keys = [k for k in z.files if k not in ('names', 'stats')]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, keys))
    np.savez_compressed(OUT / 'scores.npz', **res); st = json.loads(str(z['stats']))
    L = ['# Map refresh on UAVDT under the E3 protocol: 1,309 test frames after the refresh window, R0 seed 42', '',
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
