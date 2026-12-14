"""Resized SeaDronesSee copy for D3 training: long side 1280, labels copied unchanged
(YOLO-normalized), original sizes in sizes.json so evaluation can score in native pixels.
Source: SeaDronesSee object detection v2 in COCO format ($D3_SDS). Usage: python make_sds1280.py"""
import os
import json, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
SRC = Path(os.environ.get('D3_SDS', 'data/sds')); DST = Path(__file__).resolve().parent.parent / 'data' / 'sds1280'

def one(args):
    split, name = args
    img = cv2.imdecode(np.fromfile(str(SRC / 'images' / split / name), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]; r = 1280 / max(h, w)
    if r < 1:
        img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95]); buf.tofile(str(DST / 'images' / split / name))
    shutil.copyfile(SRC / 'labels' / split / (Path(name).stem + '.txt'), DST / 'labels' / split / (Path(name).stem + '.txt'))
    return f'{split}/{name}', [h, w]

if __name__ == '__main__':
    jobs = []
    for split in ('train', 'val', 'test'):
        for d in ('images', 'labels'):
            (DST / d / split).mkdir(parents=True, exist_ok=True)
        jobs += [(split, p.name) for p in sorted((SRC / 'images' / split).iterdir())]
    with ProcessPoolExecutor(6) as pool:
        sizes = dict(pool.map(one, jobs, chunksize=32))
    (DST / 'sizes.json').write_text(json.dumps(sizes), encoding='utf-8')
    (DST / 'dataset.yaml').write_text(f'path: {DST.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n'
        'names:\n  0: swimmer\n  1: boat\n  2: jetski\n  3: life_saving_appliances\n  4: buoy\n', encoding='utf-8')
    print(len(sizes), 'images')
