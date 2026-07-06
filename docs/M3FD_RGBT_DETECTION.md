# M3FD RGB-T Detection Baseline

This experiment line uses `/home/jinlei/database/M3FD` directly with `vi/`, `ir/`, and `labels/`. It does **not** use `M3FD_Fusion.zip` and does **not** pre-generate pixel-level fusion images.

## Data layout

```text
/home/jinlei/database/M3FD/
  vi/
  ir/
  labels/
  Annotation/
  meta/               # generated split txt files
```

`configs/m3fd.local.yaml` defines 6 classes: people, car, bus, motorcycle, lamp, truck. If an official `classes.txt` is later found, update the config and keep the official order documented.

## Check data

```bash
python scripts/check_m3fd_dataset.py --root /home/jinlei/database/M3FD
```

## Generate splits

```bash
python scripts/prepare_m3fd_splits.py --root /home/jinlei/database/M3FD --seed 0
```

The script writes stem-only files to `meta/train.txt`, `meta/val.txt`, and `meta/test.txt` with an 8:1:1 split if fixed splits are not already present.

## YOLOv8-style baseline training

Visible-only:

```bash
python scripts/train_m3fd_yolov8style_detector.py --data configs/m3fd.local.yaml --modality visible --fusion none --epochs 1 --batch 2 --imgsz 640 --device 0 --eval-every 1 --project runs/detect/m3fd_yolov8style --name smoke_visible_e1
```

Infrared-only:

```bash
python scripts/train_m3fd_yolov8style_detector.py --data configs/m3fd.local.yaml --modality infrared --fusion none --epochs 1 --batch 2 --imgsz 640 --device 0 --eval-every 1 --project runs/detect/m3fd_yolov8style --name smoke_infrared_e1
```

RGB-IR early fusion:

```bash
python scripts/train_m3fd_yolov8style_detector.py --data configs/m3fd.local.yaml --modality rgb_ir --fusion early --epochs 1 --batch 2 --imgsz 640 --device 0 --eval-every 1 --project runs/detect/m3fd_yolov8style --name smoke_rgb_ir_early_e1
```

## UNIV feature-fusion baseline

The script interfaces are present, but the minimal runnable milestone intentionally focuses on the stable YOLOv8-style baseline first. UNIV `rgb_ir + feature` fusion will use a dual-branch UNIV encoder and a simple average or `1x1` projection fusion in a follow-up change.

Planned command:

```bash
python scripts/train_m3fd_univ_yolov8style_detector.py --data configs/m3fd.local.yaml --modality rgb_ir --fusion feature --univ-weights pretrained/checkpoint0400.pth --epochs 1 --batch 1 --imgsz 640 --device 0 --project runs/detect/m3fd_univ_yolov8style --name smoke_feature_e1
```

## Evaluation

```bash
python scripts/eval_m3fd_yolov8style_detector.py --weights runs/detect/m3fd_yolov8style/smoke_visible_e1/best.pth --data configs/m3fd.local.yaml --split val --modality visible --fusion none --imgsz 640 --batch 2 --device 0 --project runs/eval/m3fd_yolov8style --name visible_val
```

## Prediction

```bash
python scripts/predict_m3fd_rgbt_detector.py --weights runs/detect/m3fd_yolov8style/smoke_rgb_ir_early_e1/best.pth --model-type yolov8style --data configs/m3fd.local.yaml --split test --modality rgb_ir --fusion early --max-images 50 --conf-thres 0.25 --save-dir runs/predict/m3fd_rgb_ir
```

## Current limitations

- No `M3FD_Fusion.zip` usage.
- No generated pixel-level fusion images.
- Current priority is a stable internal multimodal detection baseline.
- UNIV feature-fusion scripts currently expose the intended CLI and raise `NotImplementedError` until the dual-branch implementation is added.
- Future work can add foreground-aware PCCL, semantic-aware PCCL, and small-object-aware weighting.
