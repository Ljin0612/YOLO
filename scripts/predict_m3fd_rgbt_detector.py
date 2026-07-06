#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys,torch
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from torch.utils.data import DataLoader
REPO_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO_ROOT)) if str(REPO_ROOT) not in sys.path else None
from scripts.datasets.m3fd_rgbt_detection_dataset import CLASS_NAMES,M3FDRGBTDetectionDataset,collate_fn
from scripts.models.m3fd_yolov8style_detector import build_m3fd_yolov8style_detector,decode_predictions
from scripts.m3fd_train_eval_common import select_device

def draw(src,boxes,labels,scores,dst,conf):
 im=Image.open(src).convert('RGB'); sx=im.width/640; sy=im.height/640; d=ImageDraw.Draw(im)
 for b,l,s in zip(boxes,labels,scores):
  if float(s)<conf: continue
  x1,y1,x2,y2=[float(v) for v in b]; box=[x1*sx,y1*sy,x2*sx,y2*sy]; d.rectangle(box,outline='red',width=2); d.text((box[0],max(0,box[1]-12)),f"{CLASS_NAMES.get(int(l),int(l))} {float(s):.2f}",fill='red')
 im.save(dst)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--model-type',choices=['yolov8style','univ_yolov8style'],default='yolov8style'); p.add_argument('--data',default='configs/m3fd.local.yaml'); p.add_argument('--split',default='test'); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='visible'); p.add_argument('--fusion',choices=['none','early','feature'],default='none'); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default='0'); p.add_argument('--max-images',type=int,default=50); p.add_argument('--conf-thres',type=float,default=.25); p.add_argument('--save-dir',default='runs/predict/m3fd'); a=p.parse_args()
 if a.model_type!='yolov8style': raise NotImplementedError('UNIV prediction interface is reserved; use --model-type yolov8style for the current runnable baseline.')
 dev=select_device(a.device); ds=M3FDRGBTDetectionDataset(a.data,a.split,a.imgsz,a.modality,a.fusion); dl=DataLoader(ds,batch_size=1,shuffle=False,collate_fn=collate_fn); ck=torch.load(a.weights,map_location='cpu',weights_only=False); in_ch=ck.get('in_channels',6 if a.modality=='rgb_ir' and a.fusion=='early' else 3); model=build_m3fd_yolov8style_detector(nc=ds.nc,in_channels=in_ch).to(dev); model.load_state_dict(ck.get('model',ck),strict=False); model.eval(); out=Path(a.save_dir); out.mkdir(parents=True,exist_ok=True); n=0
 with torch.no_grad():
  for images,targets in dl:
   x=torch.stack([im.to(dev) for im in images]); pred=decode_predictions(model(x),a.imgsz,ds.nc,a.conf_thres,.45)[0]; t=targets[0]; stem=t['stem']
   if a.modality in ('visible','rgb_ir'): draw(t['vi_path'],pred['boxes'].cpu(),pred['labels'].cpu(),pred['scores'].cpu(),out/f'{stem.replace("/","_")}_visible_pred.jpg',a.conf_thres)
   if a.modality in ('infrared','rgb_ir'): draw(t['ir_path'],pred['boxes'].cpu(),pred['labels'].cpu(),pred['scores'].cpu(),out/f'{stem.replace("/","_")}_infrared_pred.jpg',a.conf_thres)
   n+=1
   if n>=a.max_images: break
 print(f'saved {n} predictions to {out}'); return 0
if __name__=='__main__': raise SystemExit(main())
