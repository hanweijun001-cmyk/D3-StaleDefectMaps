# D3-StaleDefectMaps

Code, detector weights and bootstrap scores for

> W. Han, D. Zhang, "Not All Missing Hot Pixels Are Equal: Stale Defect Maps and UAV Small-Object Detection" (submitted to the Journal of Electronic Imaging).

We fix the true hot pixels of a simulated RGGB Bayer sensor, vary only which third of them the defect map misses, and measure YOLOv8s small-object AP on UAVDT and SeaDronesSee. A residual-based refresh from the first 20 frames of each video restores the missing strong defects.

## Layout

| Path | Content |
|---|---|
| `code/defects.py`, `code/raw_sim.py` | Sensor model: hot-pixel positions and strengths on the Bayer mosaic (Eq. 1) |
| `code/eval_g2.py`, `code/d3_front.py` | Bayer pipeline: mosaic, defects, DPC with a given map, bilinear demosaic; detector wrapper |
| `code/e0_refresh.py` | Residual-based map refresh (Eqs. 2–3, tau = 0.09, k = 20) |
| `code/train_e1.py`, `code/uavdt_d3.yaml`, `code/make_sds1280.py` | Detector training (YOLOv8s, 640 input, seed 42) |
| `code/e3_missing.py`, `code/e3_sds.py` | Incomplete maps by strength (Sec. 4.1–4.2, Table 1, Fig. 2) on UAVDT / SeaDronesSee |
| `code/e3_uavdt_refresh.py`, `code/e3_sds_refresh.py` | Map refresh (Sec. 4.3, Table 2, Fig. 3) |
| `code/e3_loso.py`, `code/e5_checks.py` | Leave-one-video-out (Fig. S1) and same-image scale comparison |
| `code/e4_native.py` | Native-resolution injection (Sec. 5) |
| `code/ci_g2.py`, `code/e0_score*.py`, `code/fast_ap*.py`, `code/metrics_thesis.py` | COCO AP / AP_small and paired cluster bootstrap over videos (2,000 resamples) |
| `code/teaser_pick.py`, `code/teaser_render.py`, `code/make_figures_d3_v2.py` | Figures 1–3 and S1 |
| `runs/e1/{uavdt,sds}/R0/weights/last.pt` | Trained detectors used for all results |
| `runs/*/scores.npz`, `runs/*/*.md` | Bootstrap score arrays (row 0 = point estimate, rows 1–2000 = resamples) and result tables |

## Data

UAVDT and SeaDronesSee (object detection v2) are available from their authors. Point the scripts to your copies with environment variables:

```
D3_UAVDT_ROOT   UAVDT root (frames + annotations)          default data/UAVDT
D3_UAVDT_YOLO   UAVDT in YOLO format                        default data/UAVDT/yolo_v2
D3_SDS          SeaDronesSee ODv2 (COCO format)             default data/sds
D3_SDS_GT       SeaDronesSee test annotations (COCO json)   default data/sds/gt/test.json
D3_SDS_NATIVE   SeaDronesSee native-resolution test images  default data/sds/images/test
D3_YOLO_INIT    COCO-pretrained yolov8s.pt                  default yolov8s.pt
```

`code/sds_test_groups.json` lists the 8 SeaDronesSee test videos used as bootstrap clusters.

## Reproduce

```
pip install -r requirements.txt
cd code
python e3_missing.py            # UAVDT, Table 1 / Fig. 2
python e3_sds.py                # SeaDronesSee, Table 1 / Fig. 2
python e3_uavdt_refresh.py      # Table 2 / Fig. 3
python e3_sds_refresh.py
python e3_loso.py; python e5_checks.py
python make_figures_d3_v2.py    # figures from runs/*/scores.npz
```

The figures can be redrawn from the shipped `runs/*/scores.npz` without the datasets. Tested with Python 3.11, PyTorch 2.13, Ultralytics 8.4.135, one NVIDIA GPU (8 GB).

## License

MIT (see `LICENSE`). Datasets keep their own licenses.
