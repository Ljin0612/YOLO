#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,sys,torch
from pathlib import Path
from torch.utils.data import DataLoader
REPO_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO_ROOT)) if str(REPO_ROOT) not in sys.path else None
from scripts.datasets.m3fd_rgbt_detection_dataset import M3FDRGBTDetectionDataset,collate_fn
from scripts.models.m3fd_univ_rgbt_yolov8style_detector import build_m3fd_univ_rgbt_yolov8style_detector,decode_predictions
from scripts.m3fd_train_eval_common import evaluate,select_device

def main():
 p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--data',default='configs/m3fd.local.yaml'); p.add_argument('--split',default='val',choices=['train','val','test']); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='rgb_ir'); p.add_argument('--fusion',choices=['feature'],default='feature'); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--batch',type=int,default=1); p.add_argument('--device',default='0'); p.add_argument('--project',default='runs/eval/m3fd_univ_yolov8style'); p.add_argument('--name',default='eval'); p.add_argument('--conf-thres',type=float,default=.001); p.add_argument('--iou-thres',type=float,default=.6); a=p.parse_args()
 dev=select_device(a.device); pair=a.modality=='rgb_ir' and a.fusion=='feature'; ds=M3FDRGBTDetectionDataset(a.data,a.split,a.imgsz,a.modality,a.fusion,return_pair=pair); dl=DataLoader(ds,batch_size=a.batch,shuffle=False,collate_fn=collate_fn); ck=torch.load(a.weights,map_location='cpu',weights_only=False); ck_args=ck.get('args',{}) if isinstance(ck,dict) else {}; model=build_m3fd_univ_rgbt_yolov8style_detector(nc=ds.nc,modality=a.modality,fusion=a.fusion,univ_weights=None,shared_encoder=True).to(dev); model.load_state_dict(ck.get('model',ck),strict=False); metrics=evaluate(model,dl,dev,a.imgsz,a.conf_thres,a.iou_thres,ds.nc,decoder=decode_predictions); out=Path(a.project)/a.name; out.mkdir(parents=True,exist_ok=True)
 with (out/'eval_metrics.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(metrics)); w.writeheader(); w.writerow(metrics)
 order=['Precision','Recall','mAP50','mAP50:95','AP50/people','AP50/car','AP50/bus','AP50/motorcycle','AP50/lamp','AP50/truck','AP50:95/people','AP50:95/car','AP50:95/bus','AP50:95/motorcycle','AP50:95/lamp','AP50:95/truck']
 (out/'eval_summary.md').write_text('\n'.join(['# M3FD UNIV YOLOv8-style Evaluation','','| Metric | Value |','| --- | ---: |']+[f'| {k} | {float(metrics.get(k,0)):.6f} |' for k in order])+'\n',encoding='utf-8'); print(metrics); print(f'save_dir: {out}'); return 0
if __name__=='__main__': raise SystemExit(main())
