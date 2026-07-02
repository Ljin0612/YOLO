"""Run image prediction with UNIV + YOLOv8-style SeaShips detector."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch
from PIL import Image, ImageDraw
import torchvision.transforms.functional as F
REPO_ROOT=Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0,str(REPO_ROOT))
from scripts.datasets.seaships_yolo_detection_dataset import CLASS_NAMES, SeaShipsYoloDetectionDataset, load_data_yaml, resolve_split_dir
from scripts.models.univ_yolov8_detector import build_univ_yolov8_detector, decode_predictions
IMAGE_SUFFIXES={'.jpg','.jpeg','.png','.bmp','.webp'}; COLORS=['red','lime','cyan','yellow','magenta','orange']
def parse_args():
 p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--source',default=None); p.add_argument('--data',default='configs/seaships24790.local.yaml'); p.add_argument('--split',default='test',choices=['train','val','test']); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default='0'); p.add_argument('--conf-thres',type=float,default=0.25); p.add_argument('--iou-thres',type=float,default=0.45); p.add_argument('--save-dir',default='runs/predict/univ_yolov8_seaships24790/predict'); p.add_argument('--univ-weights',default=None); p.add_argument('--max-images',type=int,default=0); return p.parse_args()
def select_device(d):
 if d=='cpu' or not torch.cuda.is_available(): return torch.device('cpu')
 return torch.device(d if str(d).startswith('cuda') else f'cuda:{d}')
def iter_images(a):
 if a.source: root=Path(a.source); return sorted([p for p in (root.rglob('*') if root.is_dir() else [root]) if p.suffix.lower() in IMAGE_SUFFIXES])
 data=load_data_yaml(a.data); root=resolve_split_dir(data,a.split); return sorted(p for p in root.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES)
def main():
 a=parse_args(); device=select_device(a.device); save_dir=Path(a.save_dir); save_dir.mkdir(parents=True,exist_ok=True)
 ckpt=torch.load(a.weights,map_location='cpu',weights_only=False); model=build_univ_yolov8_detector(nc=6,univ_weights=a.univ_weights).to(device); model.load_state_dict(ckpt.get('model',ckpt),strict=False); model.eval()
 paths=iter_images(a); paths=paths[:a.max_images] if a.max_images else paths
 for image_path in paths:
  with Image.open(image_path) as im: original=im.convert('RGB')
  resized=original.resize((a.imgsz,a.imgsz),Image.BILINEAR); tensor=F.to_tensor(resized).unsqueeze(0).to(device)
  with torch.no_grad(): pred=decode_predictions(model(tensor),a.imgsz,nc=model.nc,conf_thres=a.conf_thres,iou_thres=a.iou_thres)[0]
  draw=ImageDraw.Draw(resized)
  for box,score,label in zip(pred['boxes'].cpu(),pred['scores'].cpu(),pred['labels'].cpu()):
   x1,y1,x2,y2=[float(v) for v in box]; lab=int(label); color=COLORS[lab%len(COLORS)]; name=CLASS_NAMES.get(lab,str(lab)); draw.rectangle((x1,y1,x2,y2),outline=color,width=2); draw.text((x1,max(0,y1-12)),f'{name} {float(score):.2f}',fill=color)
  out=save_dir/image_path.name; resized.save(out); print(f'saved {out} detections={len(pred["boxes"])}')
 return 0
if __name__=='__main__': raise SystemExit(main())
