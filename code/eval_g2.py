"""Run the D3 G2 pilot on sorted VisDrone val images and save COCO detections."""
import os
import argparse
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from camera_policy import boundary_density
from defects import CONDITIONS, condition_spec, generate_mask, test_seed
from metrics_thesis import ignore_map, ignored
from repairs_thesis import repair_image
from selector import mask_statistics, select_handling

DATA = Path(os.environ.get('D3_VISDRONE', 'data/visdrone'))
ANNOTATIONS = DATA / 'raw' / 'VisDrone2019-DET-val' / 'annotations'
G2 = Path(__file__).resolve().parent.parent / 'runs' / 'g2'
DEFAULT_OUT = G2 / 'eval'
VAL_COUNT = 548
DEFECT_CONDITIONS = tuple(c for c in CONDITIONS if c != 'clean' and not c.endswith('_maskerr'))
STALENESS = (0., .1, .3, .6)
DEFECT_ARMS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7')
CLEAN_RUNS = {'A0': 'R0', 'A4_clean': 'R4', 'A5_clean': 'R5', 'A6_clean': 'R6'}
PREVIEW_CONDITIONS = ('dots_1', 'col7_1', 'clu9_1')
K3 = np.ones((3, 3), dtype=np.uint8)


@dataclass
class Frame:
    bgr: np.ndarray
    h: int
    w: int
    hc: int
    wc: int
    r: float
    trim_bottom: int
    trim_right: int


def read_frame(path):
    native = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if native is None:
        raise ValueError(f'Cannot decode {path}')
    h, w = native.shape[:2]
    r = 640 / max(h, w)
    hr, wr = round(h * r), round(w * r)
    resized = cv2.resize(native, (wr, hr), interpolation=cv2.INTER_LINEAR)
    hc, wc = hr - hr % 2, wr - wr % 2
    padded = cv2.copyMakeBorder(resized[:hc, :wc], 0, (-hc) % 32, 0, (-wc) % 32,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return Frame(padded, h, w, hc, wc, r, hr - hc, wr - wc)


def sensor_masks(path, frame, condition, s_index):
    seed = test_seed(path.name, condition, 401)
    listed, values, _ = generate_mask(frame.hc, frame.wc, *condition_spec(condition),
                                      np.random.default_rng(seed))
    s = STALENESS[s_index]
    count = round(s / (1 - s) * int(listed.sum()))
    ageing = np.zeros_like(listed)
    if count:
        healthy = np.flatnonzero(listed.ravel() == 0)
        rng = np.random.default_rng(np.random.SeedSequence(list(seed.entropy) + [s_index, 999]))
        ageing.ravel()[rng.choice(healthy, size=count, replace=False)] = 1
    true = listed | ageing
    hot = (values >= 128) | (ageing != 0)
    return listed, ageing, true, hot, count


def dpc(bayer, listed):
    """Apply simultaneous replacements using only the original unlisted samples."""
    out = bayer.copy()
    h, w = bayer.shape
    ys, xs = np.nonzero(listed)
    colours = ((ys % 2) + (xs % 2))
    rb5 = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx]
    g5 = [(dy, dx) for dy in (-1, 1) for dx in (-1, 1)]
    g5 += [(-2, 0), (2, 0), (0, -2), (0, 2)]
    for colour in range(3):  # R, G (both phases), B
        y, x = ys[colours == colour], xs[colours == colour]
        wide = [(dy, dx) for dy in range(-4, 5) for dx in range(-4, 5)
                if (dy or dx) and (dy % 2 == dx % 2 if colour == 1 else dy % 2 == dx % 2 == 0)]
        for offsets in (g5 if colour == 1 else rb5, wide):
            if not len(y):
                break
            dy, dx = np.asarray(offsets).T
            yy, xx = y[:, None] + dy, x[:, None] + dx
            inbound = (0 <= yy) & (yy < h) & (0 <= xx) & (xx < w)
            yy, xx = yy.clip(0, h - 1), xx.clip(0, w - 1)
            valid = inbound & (listed[yy, xx] == 0)
            has_neighbour = valid.any(axis=1)
            if has_neighbour.any():
                yy_good, xx_good = yy[has_neighbour], xx[has_neighbour]
                candidates = np.where(valid[has_neighbour], bayer[yy_good, xx_good], np.nan)
                out[y[has_neighbour], x[has_neighbour]] = np.nanmedian(candidates, axis=1)
            y, x = y[~has_neighbour], x[~has_neighbour]
        if len(y):
            rows, cols = np.ogrid[:h, :w]
            plane = (rows % 2 + cols % 2) == colour
            samples = bayer[plane & (listed == 0)]
            if not samples.size:
                raise ValueError(f'No unlisted samples on Bayer colour plane {colour}')
            out[y, x] = samples.mean()
    return out


def annotation_data(path, frame, image_id, first_annotation_id):
    # IVC evaluate.py raw_rows and prepare_gt_and_filter, called by evaluate_multi_v2.
    annotation = ANNOTATIONS / (path.stem + '.txt')
    rows = [
        [float(value) for value in line.strip().rstrip(',').split(',')]
        for line in annotation.read_text(encoding='utf-8-sig').splitlines() if line.strip()
    ]
    _, integral = ignore_map(rows, frame.h, frame.w)
    annotations = []
    for x, y, w, h, score, category, *_ in rows:
        if score > 0 and int(category) in range(1, 11):
            if w <= 0 or h <= 0:
                raise ValueError(f'Invalid box in {annotation}')
            annotations.append(dict(id=first_annotation_id + len(annotations), image_id=image_id,
                                    category_id=int(category), bbox=[x, y, w, h], area=w*h, iscrowd=0))
    return integral, annotations


def filter_ignored(records, integral):
    bad, _ = ignored([record['bbox'] for record in records], integral)
    return [record for record, exclude in zip(records, bad) if not exclude]


def archive_path(out, condition, s=None):
    tag = 'clean' if condition == 'clean' else f'{condition}_s{s:g}'
    return out / f'{tag}.zip'


def save_archive(path, metadata, detections, ground_truth=None):
    # A temporary archive is published only when complete. Windows rename rejects an existing target.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix='.pending',
                                     delete=False) as pending:
        temp = Path(pending.name)
    try:
        with ZipFile(temp, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
            archive.writestr('manifest.json', json.dumps(metadata))
            if ground_truth is not None:
                archive.writestr('ground_truth.json', json.dumps(ground_truth))
            for arm, blocks in detections.items():
                with archive.open(f'{arm}.json', 'w') as stream:
                    stream.write(b'[')
                    for index, block in enumerate(blocks):
                        if index:
                            stream.write(b',')
                        stream.write(block)
                    stream.write(b']')
        temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)


def existing_pass(path, metadata, arms):
    if not path.exists():
        return False
    with ZipFile(path) as archive:
        saved = json.loads(archive.read('manifest.json'))
        if any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError(f'{path} has a different image set or pass configuration; use a different --out')
        required = {f'{arm}.json' for arm in arms}
        if metadata['condition'] == 'clean':
            required.add('ground_truth.json')
        if not required.issubset(archive.namelist()):
            raise ValueError(f'Incomplete archive: {path}')
    logging.info('Skipping %s', path.name)
    return True


class Inference:
    def __init__(self):
        import torch
        import torchvision
        from ultralytics import YOLO
        from ultralytics.utils import checks
        from ultralytics.utils.nms import non_max_suppression

        from d3_front import bayer_from_rgb, demosaic_bilinear, linear_to_srgb

        checks.AUTOINSTALL = False
        checks.ONLINE = False
        self.torch = torch
        self.nms = non_max_suppression
        self.bayer_from_rgb = bayer_from_rgb
        self.demosaic = demosaic_bilinear
        self.to_srgb = linear_to_srgb
        self.device = torch.device('cuda:0')
        cpu_nms = torchvision.ops.nms

        def nms_on_cpu(boxes, scores, iou_threshold):
            return cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

        # IVC evaluate_multi_v2.detector_runtime, for its CPU torchvision build.
        torchvision.ops.nms = nms_on_cpu
        self.models = {}
        for run in CLEAN_RUNS.values():
            path = G2 / run / 'weights' / 'last.pt'
            if not path.is_file():
                raise FileNotFoundError(path)
            self.models[run] = YOLO(str(path)).model.to(self.device).float().eval()
            logging.info('Loaded %s', path)

    def image_tensor(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255

    def fixed_isp_bgr(self, bayer):
        rgb = self.to_srgb(self.demosaic(bayer))
        bgr = (255 * rgb[0].flip(0).permute(1, 2, 0)).round().to(self.torch.uint8)
        return bgr.contiguous().cpu().numpy()

    def prepare_defects(self, x, frame, listed, true, hot):
        planes = np.zeros((3, 1, *frame.bgr.shape[:2]), dtype=np.float32)
        planes[:, 0, :frame.hc, :frame.wc] = np.stack((true, hot, listed))
        masks = self.torch.from_numpy(planes).to(self.device)
        t, values, m = masks[:, None]
        clean = self.bayer_from_rgb(x)
        defective = clean * (1 - t) + values * t

        # DPC draws neighbours only from the sensor content; detector padding stays intact.
        corrected = defective[0, 0].cpu().numpy().copy()
        corrected[:frame.hc, :frame.wc] = dpc(corrected[:frame.hc, :frame.wc], listed)
        corrected = self.torch.from_numpy(corrected).to(self.device)[None, None]

        defective_bgr = self.fixed_isp_bgr(defective)
        repair_mask = cv2.dilate(planes[2, 0].astype(np.uint8), K3)
        handling = select_handling(mask_statistics(repair_mask))
        repaired, _ = repair_image(defective_bgr, repair_mask, handling)
        return (t, values, m), corrected, repaired, clean, defective_bgr

    def predict(self, run, x, frame, image_id, *, defects=None, bayer=None, bypass=False):
        model = self.models[run]
        front = model.raw_front
        front.eval_defects, front.eval_bayer, front.bypass = defects, bayer, bypass
        try:
            predictions = self.nms(model(x), conf_thres=.001, iou_thres=.7, max_det=3000,
                                   nc=10, agnostic=False, multi_label=False)[0]
            boxes = predictions.cpu().numpy()
        finally:
            front.eval_defects, front.eval_bayer, front.bypass = None, None, False

        # Letterboxing adds no top/left offset. Trimmed rows/columns are outside the input content.
        boxes[:, [0, 2]] = (boxes[:, [0, 2]].clip(0, frame.wc) / frame.r).clip(0, frame.w)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]].clip(0, frame.hc) / frame.r).clip(0, frame.h)
        return [
            dict(image_id=image_id, category_id=int(c) + 1,
                 bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(score))
            for x1, y1, x2, y2, score, c in boxes if x2 > x1 and y2 > y1
        ]


def preview(engine, paths, out):
    folder = out / 'preview'
    folder.mkdir(exist_ok=True)
    for condition in PREVIEW_CONDITIONS:
        for path in paths[:3]:
            frame = read_frame(path)
            x = engine.image_tensor(frame.bgr)
            listed, ageing, true, hot, count = sensor_masks(path, frame, condition, STALENESS.index(.3))
            _, corrected, repaired, clean, defective = engine.prepare_defects(x, frame, listed, true, hot)
            m_count, n_count = int(listed.sum()), int(ageing.sum())
            print(f'{path.name} {condition} s=0.3 |M|={m_count} |N|={n_count} expected={count}', flush=True)
            if n_count != count:
                raise RuntimeError('Ageing mask count differs from the protocol formula')
            ys, xs = np.nonzero(listed)
            if not len(ys):
                raise ValueError(f'No listed defect to centre the preview for {path.name}')
            images = {
                'clean_isp': engine.fixed_isp_bgr(clean), 'defective_isp': defective,
                'dpc': engine.fixed_isp_bgr(corrected), 'a2': repaired,
                'M': listed * 255, 'N': ageing * 255, 'listed': listed * 255,
            }
            for name, image in images.items():
                # Use a common content-coordinate crop for RGB and mask views.
                image = image[:frame.hc, :frame.wc]
                image = cv2.copyMakeBorder(image, 0, max(0, 256 - frame.hc),
                                           0, max(0, 256 - frame.wc), cv2.BORDER_CONSTANT)
                y = int(np.clip(ys[0] - 128, 0, image.shape[0] - 256))
                x0 = int(np.clip(xs[0] - 128, 0, image.shape[1] - 256))
                ok, encoded = cv2.imencode('.png', image[y:y + 256, x0:x0 + 256])
                if not ok:
                    raise RuntimeError(f'Cannot encode preview for {path.name}')
                target = folder / f'{path.stem}_{condition}_s0.3_{name}.png'
                if not target.exists():
                    with target.open('xb') as file:
                        file.write(encoded.tobytes())


def evaluate_pass(engine, paths, target, metadata):
    condition, s = metadata['condition'], metadata['s']
    clean = condition == 'clean'
    arms = CLEAN_RUNS if clean else DEFECT_ARMS
    detections = {arm: [] for arm in arms}
    gt = dict(info={'description': 'VisDrone val with IVC category-0 prefilter'},
              images=[], annotations=[], categories=[dict(id=i, name=str(i)) for i in range(1, 11)])
    geometry, densities = [], []
    next_annotation_id = 1
    for image_id, path in enumerate(paths, 1):
        frame = read_frame(path)
        integral, annotations = annotation_data(path, frame, image_id, next_annotation_id)
        next_annotation_id += len(annotations)
        x = engine.image_tensor(frame.bgr)

        def predict(run, image=x, **kwargs):
            return engine.predict(run, image, frame, image_id, **kwargs)

        if clean:
            gt['images'].append(dict(id=image_id, file_name=path.name, height=frame.h, width=frame.w))
            gt['annotations'].extend(filter_ignored(annotations, integral))
            geometry.append(dict(r=frame.r, hc=frame.hc, wc=frame.wc,
                                 trim_bottom=frame.trim_bottom, trim_right=frame.trim_right))
            predictions = {arm: predict(run) for arm, run in CLEAN_RUNS.items()}
        else:
            listed, _, true, hot, _ = sensor_masks(path, frame, condition, STALENESS.index(s))
            if s == 0:
                densities.append(boundary_density(listed))
            defects, corrected, repaired, _, _ = engine.prepare_defects(x, frame, listed, true, hot)
            predictions = {
                'A1': predict('R0', defects=defects),
                'A2': predict('R0', engine.image_tensor(repaired), bypass=True),
                'A3': predict('R0', bayer=corrected),
                'A4': predict('R4', defects=defects),
                'A5': predict('R5', defects=defects),
                'A6': predict('R6', defects=defects),
                'A7': predict('R4', bayer=corrected),
            }
        for arm, records in predictions.items():
            filtered = filter_ignored(records, integral)
            if filtered:
                # Buffer COCO rows as compact bytes without retaining all Python detection dicts.
                detections[arm].append(json.dumps(filtered, separators=(',', ':'))[1:-1].encode('ascii'))
        if image_id % 20 == 0 or image_id == len(paths):
            logging.info('%s: %d/%d images', target.name, image_id, len(paths))

    if clean:
        metadata['geometry'] = geometry
    elif s == 0:
        metadata['boundary_density'] = densities
    save_archive(target, metadata, detections, gt if clean else None)
    logging.info('Saved %s', target.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    paths = sorted((DATA / 'images' / 'val').glob('*.jpg'))
    if len(paths) != VAL_COUNT:
        raise ValueError(f'Expected {VAL_COUNT} VisDrone val JPGs, found {len(paths)}')
    if args.limit is not None:
        if not 1 <= args.limit <= len(paths):
            parser.error(f'--limit must be between 1 and {len(paths)}')
        paths = paths[:args.limit]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=out / 'eval.log', level=logging.INFO, encoding='utf-8',
                        format='%(asctime)s %(levelname)s %(message)s')
    filenames = [path.name for path in paths]
    pending = []
    for condition, s in [('clean', None), *((c, s) for c in DEFECT_CONDITIONS for s in STALENESS)]:
        path = archive_path(out, condition, s)
        metadata = dict(schema=1, filenames=filenames, condition=condition, s=s)
        if not existing_pass(path, metadata, CLEAN_RUNS if condition == 'clean' else DEFECT_ARMS):
            pending.append((path, metadata))
    if pending or args.preview:
        engine = Inference()
        with engine.torch.inference_mode():
            if args.preview:
                preview(engine, paths, out)
            for target, metadata in pending:
                evaluate_pass(engine, paths, target, metadata)


if __name__ == '__main__':
    main()
