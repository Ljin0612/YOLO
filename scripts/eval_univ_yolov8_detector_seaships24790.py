"""Evaluate UNIV + YOLOv8-style detector on SeaShips24790."""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from scripts.datasets.seaships_yolo_detection_dataset import CLASS_NAMES, SeaShipsYoloDetectionDataset, collate_fn
from scripts.eval_univ_detector_seaships24790 import box_iou, compute_ap
from scripts.models.univ_yolov8_detector import build_univ_yolov8_detector, decode_predictions


def parse_args():
    p=argparse.ArgumentParser(description="Evaluate UNIV + YOLOv8-style detector on SeaShips24790.")
    p.add_argument('--weights', required=True); p.add_argument('--data', default='configs/seaships24790.local.yaml')
    p.add_argument('--split', default='val', choices=['train','val','test']); p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=1); p.add_argument('--device', default='0')
    p.add_argument('--project', default='runs/eval/univ_yolov8_seaships24790'); p.add_argument('--name', default='eval')
    p.add_argument('--num-workers', type=int, default=0); p.add_argument('--conf-thres', type=float, default=0.001); p.add_argument('--iou-thres', type=float, default=0.5)
    p.add_argument('--univ-weights', default=None)
    p.add_argument('--label-offset', type=int, default=0, help='Must be 0 for this UNIV-YOLOv8-style detector because decoder/evaluator use class ids 0-5; label_offset=1 is only for Faster R-CNN / torchvision-style detectors.')
    return p.parse_args()

def select_device(d):
    if d=='cpu' or not torch.cuda.is_available(): return torch.device('cpu')
    return torch.device(d if str(d).startswith('cuda') else f'cuda:{d}')

def _unique(values):
    return [] if values.numel() == 0 else sorted({int(v) for v in values.tolist()})

def _range_warning(name, boxes, imgsz):
    if boxes.numel() == 0:
        return
    bad = bool((boxes[:, [0, 2]] < 0).any() or (boxes[:, [1, 3]] < 0).any() or (boxes[:, [0, 2]] > imgsz).any() or (boxes[:, [1, 3]] > imgsz).any())
    if bad:
        print(f'eval warning: {name} coordinates outside image range [0, {imgsz}] sample={boxes[:3].tolist()}', flush=True)

def evaluate(model, loader, device, imgsz, conf, iou, nc=6):
    model.eval(); thresholds=[0.5+0.05*i for i in range(10)]
    buckets={thr:{c:{'scores':[],'matches':[],'gt':0} for c in range(nc)} for thr in thresholds}; tp50=fp50=gt_total=0; predictions=[]
    with torch.no_grad():
        for images, targets in loader:
            x=torch.stack([im.to(device) for im in images]); outs=decode_predictions(model(x), imgsz, nc, conf, iou)
            for out,t in zip(outs,targets):
                pb,pl,ps=out['boxes'].cpu(),out['labels'].cpu(),out['scores'].cpu(); gb,gl=t['boxes'].cpu(),t['labels'].cpu(); gt_total+=len(gb)
                if not predictions:
                    print(f'eval first sample debug: pred_count={len(pb)} gt_count={len(gb)} pred labels unique={_unique(pl)} gt labels unique={_unique(gl)} pred boxes sample={pb[:3].tolist()} gt boxes sample={gb[:3].tolist()}', flush=True)
                _range_warning('pred boxes', pb, imgsz); _range_warning('gt boxes', gb, imgsz)
                predictions.append({'image_id': int(t['image_id'][0]), 'boxes': pb.tolist(), 'labels': pl.tolist(), 'scores': ps.tolist()})
                for c in range(nc):
                    pidx=torch.where(pl==c)[0]; gidx=torch.where(gl==c)[0]; pboxes=pb[pidx]; pscores=ps[pidx]; gboxes=gb[gidx]
                    for thr in thresholds:
                        b=buckets[thr][c]; b['gt']+=len(gboxes); used=set(); order=torch.argsort(pscores, descending=True); ious=box_iou(pboxes,gboxes)
                        for oi in order.tolist():
                            m=0
                            if len(gboxes):
                                best_iou,best_j=torch.max(ious[oi], dim=0)
                                if float(best_iou)>=thr and int(best_j) not in used: m=1; used.add(int(best_j))
                            b['scores'].append(float(pscores[oi])); b['matches'].append(m)
                            if thr==0.5: tp50+=m; fp50+=1-m
    ap50={CLASS_NAMES[c]:compute_ap(buckets[0.5][c]['scores'],buckets[0.5][c]['matches'],buckets[0.5][c]['gt']) for c in range(nc)}
    aps=[]
    for thr in thresholds:
        aps += [compute_ap(buckets[thr][c]['scores'],buckets[thr][c]['matches'],buckets[thr][c]['gt']) for c in range(nc)]
    return {'Precision':tp50/max(tp50+fp50,1),'Recall':tp50/max(gt_total,1),'mAP50':sum(ap50.values())/nc,'mAP50:95':sum(aps)/len(aps), **{f'AP50/{k}':v for k,v in ap50.items()}}, predictions

def main():
    a=parse_args()
    if a.label_offset != 0:
        raise SystemExit('--label-offset must be 0 for the UNIV-YOLOv8-style detector; label_offset=1 is only for Faster R-CNN / torchvision-style detectors.')
    device=select_device(a.device); save_dir=Path(a.project)/a.name; save_dir.mkdir(parents=True, exist_ok=True)
    ds=SeaShipsYoloDetectionDataset(a.data,a.split,a.imgsz,label_offset=0); print('YOLOv8-style eval uses fixed label_offset=0; predictions and GT are matched on class ids 0-5.', flush=True); loader=DataLoader(ds,batch_size=a.batch,shuffle=False,num_workers=a.num_workers,collate_fn=collate_fn)
    ckpt=torch.load(a.weights,map_location='cpu',weights_only=False); model=build_univ_yolov8_detector(nc=6,univ_weights=a.univ_weights).to(device); model.load_state_dict(ckpt.get('model',ckpt),strict=False)
    metrics,preds=evaluate(model,loader,device,a.imgsz,a.conf_thres,a.iou_thres)
    (save_dir/'predictions.json').write_text(json.dumps(preds,indent=2),encoding='utf-8')
    lines=['# UNIV YOLOv8-style Detector Evaluation Summary','','| Metric | Value |','| --- | ---: |']+[f'| {k} | {v:.6f} |' for k,v in metrics.items()]
    (save_dir/'eval_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (save_dir/'eval_metrics.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(metrics)); w.writeheader(); w.writerow(metrics)
    print(metrics); print(f'save_dir: {save_dir}'); return 0
if __name__=='__main__': raise SystemExit(main())
