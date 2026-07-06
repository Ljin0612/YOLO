#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,sys,torch
from pathlib import Path
from torch.utils.data import DataLoader
REPO_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO_ROOT)) if str(REPO_ROOT) not in sys.path else None
from scripts.datasets.m3fd_rgbt_detection_dataset import M3FDRGBTDetectionDataset,collate_fn
from scripts.models.m3fd_yolov8style_detector import build_m3fd_yolov8style_detector
from scripts.m3fd_train_eval_common import evaluate,select_device

def main():
 p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--data',default='configs/m3fd.local.yaml'); p.add_argument('--split',default='val',choices=['train','val','test']); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='visible'); p.add_argument('--fusion',choices=['none','early'],default='none'); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--batch',type=int,default=2); p.add_argument('--device',default='0'); p.add_argument('--project',default='runs/eval/m3fd_yolov8style'); p.add_argument('--name',default='eval'); p.add_argument('--conf-thres',type=float,default=.001); p.add_argument('--iou-thres',type=float,default=.6); a=p.parse_args()
 dev=select_device(a.device); ds=M3FDRGBTDetectionDataset(a.data,a.split,a.imgsz,a.modality,a.fusion); dl=DataLoader(ds,batch_size=a.batch,shuffle=False,collate_fn=collate_fn); ck=torch.load(a.weights,map_location='cpu',weights_only=False); in_ch=ck.get('in_channels',6 if a.modality=='rgb_ir' and a.fusion=='early' else 3); model=build_m3fd_yolov8style_detector(nc=ds.nc,in_channels=in_ch).to(dev); model.load_state_dict(ck.get('model',ck),strict=False); metrics=evaluate(model,dl,dev,a.imgsz,a.conf_thres,a.iou_thres,ds.nc); out=Path(a.project)/a.name; out.mkdir(parents=True,exist_ok=True)
 with (out/'eval_metrics.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(metrics)); w.writeheader(); w.writerow(metrics)
 (out/'eval_summary.md').write_text('\n'.join(['# M3FD YOLOv8-style Evaluation','','| Metric | Value |','| --- | ---: |']+[f'| {k} | {v:.6f} |' for k,v in metrics.items()])+'\n',encoding='utf-8'); print(metrics); print(f'save_dir: {out}'); return 0
if __name__=='__main__': raise SystemExit(main())
