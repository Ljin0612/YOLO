# UNIV-YOLOv8-style-MSAdapter Experiment

## Purpose and stage
This experiment is a detection head adaptation ablation. It asks whether the old UNIV + YOLO Head was weak because YOLO-style heads are intrinsically mismatched to UNIV features, or because the previous path lacked a reasonable multi-scale adapter/neck.

It is not the final RGB-IR fusion experiment and it does not modify semantic segmentation tasks.

## Baseline results
| Model | Backbone | Detection Head | Epoch | Precision | Recall | mAP50 | mAP50:95 | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| YOLOv8-s | YOLOv8-s | YOLO Head | 300 | 0.939065 | 0.908409 | 0.927690 | 0.703618 | RGB-only strong baseline |
| YOLOv9-s | YOLOv9-s | YOLO Head | 300 | 0.944745 | 0.907301 | 0.927933 | 0.705374 | Best YOLO baseline |
| YOLOv10-s | YOLOv10-s | YOLO Head | 300 | 0.930481 | 0.896912 | 0.925600 | 0.700744 | RGB-only baseline |
| UNIV Detector | UNIV / ViT | Faster R-CNN | 300 | 0.389479 | 0.524510 | 0.711771 | 0.450564 | UNIV FRCNN baseline |
| Old UNIV-YOLO | UNIV / ViT | YOLO-style Head | 210 | - | - | 0.497600 | 0.251800 | Old YOLO adaptation |
| New UNIV-YOLOv8-MSAdapter | UNIV / ViT | YOLOv8-style Head | TBD | TBD | TBD | TBD | TBD | This PR |

## Model
RGB image → UNIV encoder → lightweight multi-scale adapter/FPN-PAN-lite → YOLOv8-style decoupled head → xyxy boxes, objectness, class predictions.

## Dataset and labels
SeaShips24790 uses YOLO labels `class_id x_center y_center width height` with class ids 0-5: container_ship, passenger_ship, cargo_ship, fishing_boat, island, floatage. YOLO labels remain 0-5. Faster R-CNN labels may use 1-6. Do not mix these mappings.

## Commands
Smoke:
```bash
CUDA_VISIBLE_DEVICES=3 python -u scripts/train_univ_yolov8_detector_seaships24790.py --data configs/seaships24790.local.yaml --epochs 1 --batch 1 --imgsz 320 --device 0 --project runs/detect/univ_yolov8_seaships24790 --name smoke_test_yolo_320 --univ-weights pretrained/checkpoint0400.pth --num-workers 0 --smoke-batches 2
```
Train e10/e50/e300 by increasing `--epochs` after checking feature shapes, label mapping, decode/NMS, and losses.
Eval:
```bash
python -u scripts/eval_univ_yolov8_detector_seaships24790.py --weights runs/detect/univ_yolov8_seaships24790/univ_yolov8_640_e10/best.pth --data configs/seaships24790.local.yaml --split test --imgsz 640 --batch 1 --device 0 --project runs/eval/univ_yolov8_seaships24790 --name univ_yolov8_640_e10_test --univ-weights pretrained/checkpoint0400.pth --conf-thres 0.001 --iou-thres 0.5
```
Predict:
```bash
python -u scripts/predict_univ_yolov8_detector_seaships24790.py --weights runs/detect/univ_yolov8_seaships24790/univ_yolov8_640_e10/best.pth --data configs/seaships24790.local.yaml --split test --imgsz 640 --device 0 --univ-weights pretrained/checkpoint0400.pth --conf-thres 0.1 --max-images 20 --save-dir runs/predict/univ_yolov8_seaships24790/e10_test_vis
```
Syntax check:
```bash
python -m py_compile scripts/train_univ_yolov8_detector_seaships24790.py scripts/eval_univ_yolov8_detector_seaships24790.py scripts/predict_univ_yolov8_detector_seaships24790.py scripts/models/univ_yolov8_detector.py
```

Do not commit data, labels, runs, results, local YAML, weights, pretrained checkpoints, `*.pt`, or `*.pth`.
