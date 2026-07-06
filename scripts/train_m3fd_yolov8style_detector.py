#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys, torch
from pathlib import Path
from torch.utils.data import DataLoader
REPO_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO_ROOT)) if str(REPO_ROOT) not in sys.path else None
from scripts.datasets.m3fd_rgbt_detection_dataset import M3FDRGBTDetectionDataset, collate_fn
from scripts.models.m3fd_yolov8style_detector import build_m3fd_yolov8style_detector
from scripts.m3fd_train_eval_common import append_csv,evaluate,select_device,set_seed,yolo_loss

def args():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='configs/m3fd.local.yaml'); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='visible'); p.add_argument('--fusion',choices=['none','early'],default='none'); p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=2); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default='0'); p.add_argument('--eval-every',type=int,default=1); p.add_argument('--project',default='runs/detect/m3fd_yolov8style'); p.add_argument('--name',default='train'); p.add_argument('--seed',type=int,default=0); p.add_argument('--resume'); p.add_argument('--num-workers',type=int,default=0); p.add_argument('--lr',type=float,default=1e-3); return p.parse_args()
def main():
 a=args(); set_seed(a.seed); dev=select_device(a.device); in_ch=6 if a.modality=='rgb_ir' and a.fusion=='early' else 3
 if a.modality=='rgb_ir' and a.fusion!='early': raise SystemExit('rgb_ir baseline requires --fusion early')
 out=Path(a.project)/a.name; out.mkdir(parents=True,exist_ok=True); tr=M3FDRGBTDetectionDataset(a.data,'train',a.imgsz,a.modality,a.fusion); va=M3FDRGBTDetectionDataset(a.data,'val',a.imgsz,a.modality,a.fusion)
 tl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.num_workers,collate_fn=collate_fn); vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=a.num_workers,collate_fn=collate_fn)
 model=build_m3fd_yolov8style_detector(nc=tr.nc,in_channels=in_ch).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); start=0; best=-1.
 if a.resume:
  ck=torch.load(a.resume,map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start=int(ck.get('epoch',0)); best=float(ck.get('best_map50',-1))
 (out/'train_meta.txt').write_text('\n'.join(f'{k}: {v}' for k,v in {'data':a.data,'split':'train','modality':a.modality,'fusion':a.fusion,'imgsz':a.imgsz,'batch':a.batch,'epochs':a.epochs,'seed':a.seed,'in_channels':in_ch,'model name':'M3FDYOLOv8StyleDetector'}.items())+'\n',encoding='utf-8')
 for ep in range(start,a.epochs):
  model.train(); totals={}; steps=0
  for images,targets in tl:
   x=torch.stack([im.to(dev) for im in images]); opt.zero_grad(); losses=yolo_loss(model(x),targets,tr.nc); losses['loss_total'].backward(); opt.step(); steps+=1
   for k,v in losses.items(): totals[k]=totals.get(k,0)+float(v.detach().cpu())
  row={'epoch':ep+1,**{k:v/max(steps,1) for k,v in totals.items()}}; metrics=None
  if a.eval_every and (ep+1)%a.eval_every==0: metrics=evaluate(model,vl,dev,a.imgsz,nc=tr.nc); row.update(metrics)
  append_csv(out/'train_log.csv',row); ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'best_map50':best,'args':vars(a),'in_channels':in_ch}; torch.save(ck,out/'last.pth')
  if metrics and metrics['mAP50']>best: best=metrics['mAP50']; ck['best_map50']=best; torch.save(ck,out/'best.pth')
  print(f"epoch {ep+1}/{a.epochs} loss={row.get('loss_total',0):.4f} mAP50={row.get('mAP50','')}")
 print(f'save_dir: {out}'); return 0
if __name__=='__main__': raise SystemExit(main())
