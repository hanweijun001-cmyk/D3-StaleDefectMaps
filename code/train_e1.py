"""D3 E1 main training. Usage: python train_e1.py <dataset> R0|R4|R5|R6 [seed] [epochs]
YOLOv8s from COCO weights, <dataset> train, 100 epochs, 640, batch 16, SGD lr0 0.01, wd 5e-4, seed 42, AMP; last.pt.
Outputs: ../runs/e1/<dataset>/<run>[_s<seed>]/ ; run log line appended to ../runs/e1/RUNLOG.md
"""
import os
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parent / 'runs' / 'e1'
OUT.mkdir(parents=True, exist_ok=True)

import torch
import torchvision

_cpu_nms = torchvision.ops.nms


def _nms_on_cpu(boxes, scores, iou_threshold):
    return _cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)


torchvision.ops.nms = _nms_on_cpu
import ultralytics.utils.checks as checks
checks.AUTOINSTALL = False
checks.ONLINE = False
import ultralytics.engine.trainer as utrainer
utrainer.check_amp = lambda *a, **k: True
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from d3_front import RawDetectionModel

DATASETS = {'visdrone': HERE / 'visdrone_d3.yaml', 'uavdt': HERE / 'uavdt_d3.yaml',
            'sds': HERE.parent / 'data' / 'sds1280' / 'dataset.yaml'}
WEIGHTS = os.environ.get('D3_YOLO_INIT', 'yolov8s.pt')
RUNS = {
    'R0': dict(learn=False, train_defects=False),
    'R4': dict(learn=False, train_defects=True),
    'R5': dict(learn=True, train_defects=True),
    'R6': dict(learn=True, train_defects=True, in_mask=True, map_drop=(0.0, 0.6)),
}


def main(ds, run, seed=42, epochs=100):
    fk = dict(p_defect=0.5, seed=seed, **RUNS[run])

    class RawTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            m = RawDetectionModel(cfg or 'yolov8s.yaml', nc=self.data['nc'], verbose=verbose, front_kwargs=fk)
            if weights:
                m.load(weights)
            if not fk['learn']:
                for p in m.raw_front.parameters():
                    p.requires_grad = False
            return m

    t0 = time.time()
    model = YOLO(WEIGHTS)
    name = run if seed == 42 else f'{run}_s{seed}'
    model.train(trainer=RawTrainer, data=str(DATASETS[ds]), epochs=epochs, imgsz=640, batch=16, workers=2, device=0,
                optimizer='SGD', lr0=0.01, weight_decay=0.0005, seed=seed, deterministic=True,
                project=str(OUT / ds), name=name, exist_ok=False, plots=False, verbose=True, amp=True)
    hours = (time.time() - t0) / 3600
    with open(OUT / 'RUNLOG.md', 'a', encoding='utf-8') as f:
        f.write(f'- {ds} {run} seed {seed}: {json.dumps(fk)}; {epochs} ep; {hours:.2f} h; weights {OUT / ds / name / "weights" / "last.pt"}\n')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]) if len(a) > 2 else 42, int(a[3]) if len(a) > 3 else 100)
