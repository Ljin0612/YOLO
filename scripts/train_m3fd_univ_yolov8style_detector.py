#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys, torch
from pathlib import Path
from torch.utils.data import DataLoader
REPO_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO_ROOT)) if str(REPO_ROOT) not in sys.path else None
from scripts.datasets.m3fd_rgbt_detection_dataset import M3FDRGBTDetectionDataset, collate_fn
from scripts.models.m3fd_univ_rgbt_yolov8style_detector import build_m3fd_univ_rgbt_yolov8style_detector, decode_predictions
from scripts.m3fd_train_eval_common import append_csv,evaluate,move_images_to_device,select_device,set_seed,yolo_loss

def args():
 p=argparse.ArgumentParser(); p.add_argument('--data',default='configs/m3fd.local.yaml'); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='rgb_ir'); p.add_argument('--fusion',choices=['feature'],default='feature'); p.add_argument('--univ-weights',default=None); p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=1); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default='0'); p.add_argument('--eval-every',type=int,default=1); p.add_argument('--project',default='runs/detect/m3fd_univ_yolov8style'); p.add_argument('--name',default='train'); p.add_argument('--seed',type=int,default=0); p.add_argument('--resume'); p.add_argument('--num-workers',type=int,default=0); p.add_argument('--lr',type=float,default=1e-4); g=p.add_mutually_exclusive_group(); g.add_argument('--freeze-backbone',dest='freeze_backbone',action='store_true'); g.add_argument('--no-freeze-backbone',dest='freeze_backbone',action='store_false'); p.set_defaults(freeze_backbone=None); return p.parse_args()

def _shape(x):
 if isinstance(x,dict): return {k:tuple(v.shape) for k,v in x.items()}
 return tuple(x.shape)

def main():
 a=args(); set_seed(a.seed); dev=select_device(a.device); out=Path(a.project)/a.name; out.mkdir(parents=True,exist_ok=True)
 return_pair=(a.modality=='rgb_ir' and a.fusion=='feature')
 tr=M3FDRGBTDetectionDataset(a.data,'train',a.imgsz,a.modality,a.fusion,return_pair=return_pair); va=M3FDRGBTDetectionDataset(a.data,'val',a.imgsz,a.modality,a.fusion,return_pair=return_pair)
 tl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.num_workers,collate_fn=collate_fn); vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=a.num_workers,collate_fn=collate_fn)
 model=build_m3fd_univ_rgbt_yolov8style_detector(nc=tr.nc,modality=a.modality,fusion=a.fusion,univ_weights=a.univ_weights,shared_encoder=True,freeze_backbone=a.freeze_backbone).to(dev)
 trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
 frozen_params=sum(p.numel() for p in model.parameters() if not p.requires_grad)
 if a.freeze_backbone is True and not model.univ_weights_exists:
  print('WARNING: freezing randomly initialized UNIV encoder; this is not a valid train-from-scratch baseline.')
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr); start=0; best=-1.
 if a.resume:
  ck=torch.load(a.resume,map_location='cpu',weights_only=False); model.load_state_dict(ck['model'],strict=False); start=int(ck.get('epoch',0)); best=float(ck.get('best_map5095',-1));
  if 'optimizer' in ck:
   try: opt.load_state_dict(ck['optimizer'])
   except Exception as e: print(f'WARNING: optimizer state was not restored: {e}')
 first_images,first_targets=next(iter(tl)); first_x=move_images_to_device(first_images,dev)
 with torch.no_grad(): first_pred=model(first_x)
 labels=torch.cat([t['labels'] for t in first_targets]) if first_targets else torch.zeros(0,dtype=torch.long)
 debug={'visible shape': _shape(first_x)['visible'] if isinstance(first_x,dict) else (tuple(first_x.shape) if a.modality=='visible' else 'n/a'), 'infrared shape': _shape(first_x)['infrared'] if isinstance(first_x,dict) else (tuple(first_x.shape) if a.modality=='infrared' else 'n/a'), 'boxes shape': [tuple(t['boxes'].shape) for t in first_targets], 'labels unique': labels.unique().tolist(), 'pred shape': [tuple(p.shape) for p in first_pred]}
 meta={'data path':tr.data['path'],'modality':a.modality,'fusion':a.fusion,'imgsz':a.imgsz,'batch':a.batch,'epochs':a.epochs,'device':str(dev),'univ_weights path':a.univ_weights,'weights_exists':model.univ_weights_exists,'freeze_backbone final value':model.freeze_backbone,'trainable parameter count':trainable_params,'frozen parameter count':frozen_params,'UNIV weights loaded':model.univ_weights_loaded,'shared_encoder':model.shared_encoder,'model parameters':sum(p.numel() for p in model.parameters()), **debug}
 (out/'train_meta.txt').write_text('\n'.join(f'{k}: {v}' for k,v in meta.items())+'\n',encoding='utf-8'); print('\n'.join(f'{k}: {v}' for k,v in meta.items()))
 for ep in range(start,a.epochs):
  model.train(); totals={}; steps=0
  for images,targets in tl:
   x=move_images_to_device(images,dev); opt.zero_grad(); losses=yolo_loss(model(x),targets,tr.nc); losses['loss_total'].backward(); opt.step(); steps+=1
   for k,v in losses.items(): totals[k]=totals.get(k,0)+float(v.detach().cpu())
  row={'epoch':ep+1,**{k:v/max(steps,1) for k,v in totals.items()},'evaluated':False,'Precision':'','Recall':'','mAP50':'','mAP50:95':''}; metrics=None
  if a.eval_every and (ep+1)%a.eval_every==0: metrics=evaluate(model,vl,dev,a.imgsz,nc=tr.nc,decoder=decode_predictions); row.update(metrics); row['evaluated']=True
  append_csv(out/'train_log.csv',row); ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':ep+1,'best_map5095':best,'args':vars(a)}; torch.save(ck,out/'last.pth')
  score=float(metrics['mAP50:95']) if metrics else -1
  if metrics and score>best: best=score; ck['best_map5095']=best; torch.save(ck,out/'best.pth')
  print(f"epoch {ep+1}/{a.epochs} loss={row.get('loss_total',0):.4f} mAP50:95={row.get('mAP50:95','')}")
 print(f'save_dir: {out}'); return 0
if __name__=='__main__': raise SystemExit(main())
