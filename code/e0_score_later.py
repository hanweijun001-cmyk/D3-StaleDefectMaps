"""E0-AP on frames AFTER the refresh window only.
The 20 refresh frames lie at or before 358 of the 1,667 test frames; this re-scores the stored detections on the other 1,309.
Writes runs/e0/ap/e0_ap_results_later.md.  Usage: python e0_score_later.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ci_g2, e0_refresh as E, e0_score as S
from e0_eval import OUT, SETTINGS, tag

ARMS = ('A3', 'A3r', 'A3o', 'A7', 'A7r')
_C = {}

def subset():
    names = [str(x) for x in np.load(OUT / 'clean.npz')['names']]
    last = {q: int(E.stream_paths(q)[0][19].stem[3:]) for q in {n.split('_')[0] for n in names}}
    keep = [i for i, n in enumerate(names) if int(n.split('img')[1][:6]) > last[n.split('_')[0]]]
    return keep, [names[i] for i in keep]

def job(file, arm):
    if not _C:
        keep, names = subset(); _C['coco'], _C['w'], _ = S.gt_and_weights(names); _C['new'] = {o: k + 1 for k, o in enumerate(keep)}
    d = np.load(OUT / file)[arm]
    p = [dict(image_id=_C['new'][int(i)], category_id=int(c) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
         for i, x1, y1, x2, y2, s, c in d if int(i) in _C['new']]
    return file, arm, ci_g2.score(_C['coco'], p, _C['w'])

if __name__ == '__main__':
    jobs = [('clean.npz', a) for a in ('A0', 'A4_clean')] + [(f'{tag(*s)}.npz', a) for s in SETTINGS for a in ARMS]
    with ProcessPoolExecutor(4) as pool:
        res = {(f, a): v for f, a, v in pool.map(job, *zip(*jobs))}
    np.savez_compressed(OUT / 'scores_later.npz', **{f'{f}__{a}': v for (f, a), v in res.items()})
    L = [f'# E0-AP, frames after the refresh window only ({len(subset()[0])} frames)', '']
    for col, m in ((1, 'AP_small'), (0, 'AP')):
        L += [f'## {m}', '', f"Clean: A0 {res['clean.npz', 'A0'][0, col]:.2f}, A4_clean {res['clean.npz', 'A4_clean'][0, col]:.2f}", '',
              '| Setting | ' + ' | '.join(ARMS) + ' | A3r − A3 | A3o − A3r | A3r − A7 |', '|' + ' --- |' * (len(ARMS) + 4)]
        for s in SETTINGS:
            f = f'{tag(*s)}.npz'; g = lambda a: res[f, a][:, col]
            L.append(f'| {tag(*s)} | ' + ' | '.join(f'{g(a)[0]:.2f}' for a in ARMS) + ' | ' +
                     ' | '.join(S.fmt(g(x) - g(y)) for x, y in (('A3r', 'A3'), ('A3o', 'A3r'), ('A3r', 'A7'))) + ' |')
        L.append('')
    (OUT / 'e0_ap_results_later.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L))
