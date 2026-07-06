"""Small YOLOv8-style anchor-free detector for M3FD smoke-test baselines."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

class ConvBnSilu(nn.Sequential):
    def __init__(self,c1:int,c2:int,k:int=3,s:int=1): super().__init__(nn.Conv2d(c1,c2,k,s,padding=k//2,bias=False),nn.BatchNorm2d(c2),nn.SiLU(inplace=True))
class Head(nn.Module):
    def __init__(self,c:int,nc:int): super().__init__(); self.net=nn.Sequential(ConvBnSilu(c,c),nn.Conv2d(c,5+nc,1))
    def forward(self,x): return self.net(x)
class M3FDYOLOv8StyleDetector(nn.Module):
    strides=(8,16,32)
    def __init__(self,nc:int=6,in_channels:int=3,width:int=64):
        super().__init__(); self.nc=nc; self.in_channels=in_channels
        self.stem=nn.Sequential(ConvBnSilu(in_channels,width,3,2),ConvBnSilu(width,width,3,2))
        self.c3=nn.Sequential(ConvBnSilu(width,width*2,3,2),ConvBnSilu(width*2,width*2))
        self.c4=nn.Sequential(ConvBnSilu(width*2,width*4,3,2),ConvBnSilu(width*4,width*4))
        self.c5=nn.Sequential(ConvBnSilu(width*4,width*8,3,2),ConvBnSilu(width*8,width*8))
        self.heads=nn.ModuleList([Head(width*2,nc),Head(width*4,nc),Head(width*8,nc)])
    def forward(self,x):
        x=self.stem(x); p3=self.c3(x); p4=self.c4(p3); p5=self.c5(p4); return [h(f) for h,f in zip(self.heads,[p3,p4,p5])]

def build_m3fd_yolov8style_detector(**kw): return M3FDYOLOv8StyleDetector(**kw)

def decode_predictions(preds,imgsz,nc=6,conf_thres=0.25,iou_thres=0.45,max_det=300):
    ih,iw=(imgsz,imgsz) if isinstance(imgsz,int) else imgsz; outs=[]
    for bi in range(preds[0].shape[0]):
        ba=[];sa=[];la=[]
        for pred,stride in zip(preds,M3FDYOLOv8StyleDetector.strides):
            p=pred[bi]; h,w=p.shape[-2:]; dist=F.softplus(p[:4]); obj=p[4:5]; cls=p[5:5+nc]
            yy,xx=torch.meshgrid(torch.arange(h,device=p.device),torch.arange(w,device=p.device),indexing='ij'); cx=(xx.float()+.5)*stride; cy=(yy.float()+.5)*stride
            boxes=torch.stack(((cx-dist[0]*stride).clamp(0,iw).reshape(-1),(cy-dist[1]*stride).clamp(0,ih).reshape(-1),(cx+dist[2]*stride).clamp(0,iw).reshape(-1),(cy+dist[3]*stride).clamp(0,ih).reshape(-1)),1)
            cs,lab=cls.sigmoid().reshape(nc,-1).max(0); scores=cs*obj.sigmoid().reshape(-1); keep=scores>conf_thres
            if keep.any(): ba.append(boxes[keep]); sa.append(scores[keep]); la.append(lab[keep])
        if ba:
            boxes=torch.cat(ba); scores=torch.cat(sa); labels=torch.cat(la); keep=batched_nms(boxes,scores,labels,iou_thres)[:max_det]; outs.append({'boxes':boxes[keep],'scores':scores[keep],'labels':labels[keep]})
        else: outs.append({'boxes':torch.zeros((0,4),device=preds[0].device),'scores':torch.zeros(0,device=preds[0].device),'labels':torch.zeros(0,dtype=torch.long,device=preds[0].device)})
    return outs
