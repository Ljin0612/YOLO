# Install UNIV-YOLOv8-style Detection Head Adaptation

## Create Conda environment
```bash
conda create -n univ_yolov8 python=3.10 -y
conda activate univ_yolov8
pip install -U pip setuptools wheel
```

## Install PyTorch
Choose the PyTorch command according to the server driver and CUDA compatibility.

CUDA 12.1:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

CUDA 11.8:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Legacy CUDA 11.7 / PyTorch 1.13:
```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1+cu117 -f https://download.pytorch.org/whl/torch_stable.html
```

## Install project dependencies
```bash
pip install -r requirements-univ-yolov8.txt
```
PyTorch is intentionally not pinned in requirements files because installation depends on the target server CUDA version.

## Check CUDA and PyTorch
```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torchvision:", __import__("torchvision").__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device name:", torch.cuda.get_device_name(0))
PY
```

## Check core dependencies
```bash
python - <<'PY'
import numpy
import cv2
import timm
import einops
import pycocotools
import torchmetrics
print("numpy:", numpy.__version__)
print("opencv:", cv2.__version__)
print("timm:", timm.__version__)
print("dependencies ok")
PY
```

## Prepare UNIV weights
Place the UNIV pretrained checkpoint at:
```text
pretrained/checkpoint0400.pth
```
`pretrained/` should not be committed to GitHub.

## Prepare SeaShips24790 local config
```bash
cp configs/seaships24790.yaml configs/seaships24790.local.yaml
```
Then edit:
```yaml
path: /path/to/SeaShips24790
```
`configs/*.local.yaml` should not be committed to GitHub.

## Smoke test
```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_univ_yolov8_detector_seaships24790.py \
  --data configs/seaships24790.local.yaml \
  --epochs 1 \
  --batch 1 \
  --imgsz 320 \
  --device 0 \
  --project runs/detect/univ_yolov8_seaships24790 \
  --name smoke_test_yolo_320 \
  --univ-weights pretrained/checkpoint0400.pth \
  --num-workers 0 \
  --smoke-batches 2
```

## Syntax check
```bash
python -m py_compile \
  scripts/train_univ_yolov8_detector_seaships24790.py \
  scripts/eval_univ_yolov8_detector_seaships24790.py \
  scripts/predict_univ_yolov8_detector_seaships24790.py \
  scripts/models/univ_yolov8_detector.py
```
