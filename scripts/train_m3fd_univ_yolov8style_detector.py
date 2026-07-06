#!/usr/bin/env python3
"""M3FD UNIV-YOLOv8-style baseline wrapper. Visible/infrared delegate to the existing UNIV detector; feature fusion is reserved as a stable interface."""
from __future__ import annotations
import argparse

def main():
 p=argparse.ArgumentParser(); p.add_argument('--modality',choices=['visible','infrared','rgb_ir'],default='visible'); p.add_argument('--fusion',choices=['early','feature'],default='feature'); p.add_argument('--univ-weights',default='pretrained/checkpoint0400.pth'); p.add_argument('--data',default='configs/m3fd.local.yaml'); p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=1); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default='0'); p.add_argument('--project',default='runs/detect/m3fd_univ_yolov8style'); p.add_argument('--name',default='train'); p.add_argument('--seed',type=int,default=0); p.add_argument('--eval-every',type=int,default=1); p.add_argument('--resume'); a=p.parse_args()
 raise NotImplementedError('UNIV M3FD baseline interface is reserved. Current minimal runnable baseline supports M3FD YOLOv8-style visible/infrared/rgb_ir early fusion; UNIV feature fusion will be added without changing SeaShips scripts.')
if __name__=='__main__': raise SystemExit(main())
