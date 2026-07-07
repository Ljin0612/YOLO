from __future__ import annotations
import csv, random
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from scripts.datasets.m3fd_rgbt_detection_dataset import CLASS_NAMES
from scripts.eval_univ_detector_seaships24790 import box_iou, compute_ap
from scripts.models.m3fd_yolov8style_detector import M3FDYOLOv8StyleDetector, decode_predictions

def select_device(d): return torch.device('cpu') if d=='cpu' or not torch.cuda.is_available() else torch.device(d if str(d).startswith('cuda') else f'cuda:{d}')
def set_seed(seed): random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def move_images_to_device(images, device):
    first = images[0]
    if isinstance(first, dict):
        return {key: torch.stack([sample[key].to(device) for sample in images]) for key in first}
    return torch.stack([im.to(device) for im in images])
def append_csv(path:Path,row:dict):
    old=[]; fields=[]
    if path.exists():
        with path.open(newline='',encoding='utf-8') as f: r=csv.DictReader(f); fields=list(r.fieldnames or []); old=list(r)
    fields += [k for k in row if k not in fields]
    with path.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(old); w.writerow(row)
def yolo_loss(preds,targets,nc=6):
    dev=preds[0].device; lb=lo=lc=torch.tensor(0.,device=dev)
    for pred,stride in zip(preds,M3FDYOLOv8StyleDetector.strides):
        b,_,h,w=pred.shape; ct=torch.zeros((b,nc,h,w),device=dev); ot=torch.zeros((b,1,h,w),device=dev); bt=torch.zeros((b,4,h,w),device=dev); pos=torch.zeros((b,1,h,w),dtype=torch.bool,device=dev)
        for bi,t in enumerate(targets):
            for box,label in zip(t['boxes'].to(dev),t['labels'].to(dev).clamp(0,nc-1)):
                cx=(box[0]+box[2])/2; cy=(box[1]+box[3])/2; gx=torch.clamp((cx/stride).long(),0,w-1); gy=torch.clamp((cy/stride).long(),0,h-1)
                ct[bi,label,gy,gx]=1; ot[bi,0,gy,gx]=1; pos[bi,0,gy,gx]=True; ax=(gx.float()+.5)*stride; ay=(gy.float()+.5)*stride; bt[bi,:,gy,gx]=torch.stack(((ax-box[0])/stride,(ay-box[1])/stride,(box[2]-ax)/stride,(box[3]-ay)/stride)).clamp(min=0)
        lo=lo+F.binary_cross_entropy_with_logits(pred[:,4:5],ot); lc=lc+F.binary_cross_entropy_with_logits(pred[:,5:5+nc],ct)
        if pos.any(): lb=lb+F.smooth_l1_loss(F.softplus(pred[:,:4])[pos.expand_as(pred[:,:4])],bt[pos.expand_as(pred[:,:4])])
    return {'loss_box':lb,'loss_obj':lo,'loss_cls':lc,'loss_total':lb*5+lo+lc}
def evaluate(model,loader,device,imgsz,conf=0.001,iou=0.6,nc=6,decoder=decode_predictions):
    model.eval(); thresholds=[.5+.05*i for i in range(10)]; buckets={t:{c:{'scores':[],'matches':[],'gt':0} for c in range(nc)} for t in thresholds}; tp=fp=gt=0
    with torch.no_grad():
        for images,targets in loader:
            x=move_images_to_device(images,device); outs=decoder(model(x),imgsz,nc,conf,iou)
            for out,t in zip(outs,targets):
                pb,pl,ps=out['boxes'].cpu(),out['labels'].cpu(),out['scores'].cpu(); gb,gl=t['boxes'].cpu(),t['labels'].cpu(); gt+=len(gb)
                for c in range(nc):
                    pidx=torch.where(pl==c)[0]; gidx=torch.where(gl==c)[0]; pboxes=pb[pidx]; pscores=ps[pidx]; gboxes=gb[gidx]
                    for thr in thresholds:
                        b=buckets[thr][c]; b['gt']+=len(gboxes); used=set(); order=torch.argsort(pscores,descending=True); ious=box_iou(pboxes,gboxes)
                        for oi in order.tolist():
                            m=0
                            if len(gboxes):
                                best,j=torch.max(ious[oi],0)
                                if float(best)>=thr and int(j) not in used: m=1; used.add(int(j))
                            b['scores'].append(float(pscores[oi])); b['matches'].append(m)
                            if thr==.5: tp+=m; fp+=1-m
    ap50={CLASS_NAMES[c]:compute_ap(buckets[.5][c]['scores'],buckets[.5][c]['matches'],buckets[.5][c]['gt']) for c in range(nc)}
    aps=[compute_ap(buckets[t][c]['scores'],buckets[t][c]['matches'],buckets[t][c]['gt']) for t in thresholds for c in range(nc)]
    metrics={'Precision':tp/max(tp+fp,1),'Recall':tp/max(gt,1),'mAP50':sum(ap50.values())/nc,'mAP50:95':sum(aps)/len(aps)}
    metrics.update({f'AP50/{k}':v for k,v in ap50.items()}); metrics.update({f'AP50:95/{CLASS_NAMES[c]}':sum(compute_ap(buckets[t][c]['scores'],buckets[t][c]['matches'],buckets[t][c]['gt']) for t in thresholds)/len(thresholds) for c in range(nc)})
    return metrics
