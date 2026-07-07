# M3FD RGB-T Detection Baseline

This experiment line uses `/home/jinlei/database/M3FD_Detection` directly with `vi/`, `ir/`, and `labels/`. It does **not** use `M3FD_Fusion.zip` and does **not** pre-generate pixel-level fusion images.

## Data layout

```text
/home/jinlei/database/M3FD_Detection/
  vi/
  ir/
  labels/
  Annotation/
  meta/               # generated split txt files
```

`configs/m3fd.local.yaml` defines 6 classes: people, car, bus, motorcycle, lamp, truck. If an official `classes.txt` is later found, update the config and keep the official order documented.

## Check data

```bash
python scripts/check_m3fd_dataset.py --root /home/jinlei/database/M3FD_Detection
```

## Generate splits

```bash
python scripts/prepare_m3fd_splits.py --root /home/jinlei/database/M3FD_Detection --seed 0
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

The UNIV M3FD detector is implemented in `scripts/models/m3fd_univ_rgbt_yolov8style_detector.py`. It supports `visible`, `infrared`, and `rgb_ir` modalities. In `rgb_ir --fusion feature`, visible and infrared images are encoded with a shared UNIV encoder by default, each YOLO-scale feature is fused as `0.5 * visible_feature + 0.5 * infrared_feature`, and the fused features are passed to the YOLOv8-style detection heads.

Smoke command:

```bash
python scripts/train_m3fd_univ_yolov8style_detector.py --data configs/m3fd.smoke.yaml --modality rgb_ir --fusion feature --epochs 1 --batch 1 --imgsz 640 --device 0 --eval-every 1 --project runs/detect/m3fd_univ_yolov8style --name smoke_rgb_ir_feature_tiny_e1_no_pretrained --seed 0
```

No-pretrained full training:

```bash
python scripts/train_m3fd_univ_yolov8style_detector.py --data configs/m3fd.local.yaml --modality rgb_ir --fusion feature --epochs 100 --batch 1 --imgsz 640 --device 0 --eval-every 1 --project runs/detect/m3fd_univ_yolov8style --name m3fd_univ_yolov8style_rgb_ir_feature_e100_no_pretrained --seed 0
```

Pretrained full training:

```bash
python scripts/train_m3fd_univ_yolov8style_detector.py --data configs/m3fd.local.yaml --modality rgb_ir --fusion feature --epochs 100 --batch 1 --imgsz 640 --device 0 --eval-every 1 --univ-weights /home/jinlei/code/2fusion-univ-yolov8s-seaships24790-baseline/pretrained/checkpoint0400.pth --project runs/detect/m3fd_univ_yolov8style --name m3fd_univ_yolov8style_rgb_ir_feature_e100_pretrained --seed 0
```

If that checkpoint path is not present on the machine, use the older repository path instead: `/home/jinlei/code/YOLO-UNIV-yolov8s-seaships24790-baseline/pretrained/checkpoint0400.pth`. If `--univ-weights` is omitted or the file is missing, the model prints and records that the UNIV encoder is randomly initialized.

## Evaluation

YOLOv8-style baseline evaluation:

```bash
python scripts/eval_m3fd_yolov8style_detector.py --weights runs/detect/m3fd_yolov8style/smoke_visible_e1/best.pth --data configs/m3fd.local.yaml --split val --modality visible --fusion none --imgsz 640 --batch 2 --device 0 --project runs/eval/m3fd_yolov8style --name visible_val
```

UNIV feature-fusion evaluation:

```bash
python scripts/eval_m3fd_univ_yolov8style_detector.py --weights runs/detect/m3fd_univ_yolov8style/m3fd_univ_yolov8style_rgb_ir_feature_e100_no_pretrained/best.pth --data configs/m3fd.local.yaml --split val --modality rgb_ir --fusion feature --imgsz 640 --batch 1 --device 0 --project runs/eval/m3fd_univ_yolov8style --name rgb_ir_feature_val
```

## Prediction

YOLOv8-style baseline prediction:

```bash
python scripts/predict_m3fd_rgbt_detector.py --weights runs/detect/m3fd_yolov8style/smoke_rgb_ir_early_e1/best.pth --model-type yolov8style --data configs/m3fd.local.yaml --split test --modality rgb_ir --fusion early --max-images 50 --conf-thres 0.25 --save-dir runs/predict/m3fd_rgb_ir
```

UNIV feature-fusion prediction:

```bash
python scripts/predict_m3fd_univ_yolov8style_detector.py --weights runs/detect/m3fd_univ_yolov8style/m3fd_univ_yolov8style_rgb_ir_feature_e100_no_pretrained/best.pth --data configs/m3fd.local.yaml --split test --modality rgb_ir --fusion feature --imgsz 640 --device 0 --conf-thres 0.25 --max-images 50 --save-dir runs/predict/m3fd_univ_rgb_ir_feature
```

## Current limitations

- No `M3FD_Fusion.zip` usage.
- No generated pixel-level fusion images.
- Current UNIV feature fusion is intentionally simple average fusion only.
- `--resume` restores model state and attempts optimizer restoration when the checkpoint contains optimizer state.
- Future work can add concat + `1x1` convolution fusion, foreground-aware PCCL, semantic-aware PCCL, and small-object-aware weighting.
