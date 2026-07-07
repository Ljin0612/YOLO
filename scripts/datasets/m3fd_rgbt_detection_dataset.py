"""M3FD RGB-T detection dataset using vi/ir image pairs and YOLO txt labels."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import yaml

IMAGE_SUFFIXES={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
CLASS_NAMES={0:'people',1:'car',2:'bus',3:'motorcycle',4:'lamp',5:'truck'}
NUM_CLASSES=6

def load_data_yaml(path: str|Path) -> dict[str,Any]:
    p=Path(path).expanduser();
    if not p.exists(): raise FileNotFoundError(f'M3FD data config not found: {p}')
    data=yaml.safe_load(p.read_text(encoding='utf-8')) or {}
    root=Path(data.get('path','')).expanduser();
    if not root.is_absolute(): root=(p.parent/root).resolve()
    data['path']=str(root); return data

def _dir(root: Path, value: str) -> Path:
    p=Path(value).expanduser(); return p if p.is_absolute() else root/p

def find_image(directory: Path, stem: str) -> Path:
    base=directory/stem
    for suf in IMAGE_SUFFIXES:
        p=base.with_suffix(suf)
        if p.exists(): return p
    hits=[p for p in directory.rglob(Path(stem).name+'*') if p.is_file() and p.with_suffix('').relative_to(directory).as_posix()==stem and p.suffix.lower() in IMAGE_SUFFIXES]
    if hits: return hits[0]
    raise FileNotFoundError(f'No image found for stem {stem} under {directory}')

def yolo_to_xyxy(vals: list[float], w:int, h:int) -> list[float]:
    x,y,bw,bh=vals; return [max(0,(x-bw/2)*w), max(0,(y-bh/2)*h), min(float(w),(x+bw/2)*w), min(float(h),(y+bh/2)*h)]

class M3FDRGBTDetectionDataset(Dataset):
    """Return visible/infrared/rgb_ir tensors plus variable-length detection targets."""
    def __init__(self, data: str|Path='configs/m3fd.local.yaml', split: str='train', imgsz:int=640, modality:str='visible', fusion:str='none', return_pair:bool=False) -> None:
        if split not in {'train','val','test'}: raise ValueError('split must be train/val/test')
        if modality not in {'visible','infrared','rgb_ir'}: raise ValueError('modality must be visible/infrared/rgb_ir')
        self.data=load_data_yaml(data); self.root=Path(self.data['path']); self.split=split; self.imgsz=int(imgsz); self.modality=modality; self.fusion=fusion; self.return_pair=return_pair
        self.vi_dir=_dir(self.root,self.data.get('vi','vi')); self.ir_dir=_dir(self.root,self.data.get('ir','ir')); self.label_dir=_dir(self.root,self.data.get('labels','labels'))
        split_file=_dir(self.root,self.data.get(split, f"{self.data.get('meta','meta')}/{split}.txt"))
        if not split_file.exists(): raise FileNotFoundError(f'Missing split file: {split_file}. Run scripts/prepare_m3fd_splits.py first.')
        self.stems=[line.strip() for line in split_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not self.stems: raise FileNotFoundError(f'No samples listed in {split_file}')
        self.names={int(k):v for k,v in (self.data.get('names') or CLASS_NAMES).items()}; self.nc=int(self.data.get('nc',NUM_CLASSES))
    def __len__(self): return len(self.stems)
    def _target(self, stem: str, w:int, h:int, sx:float, sy:float, idx:int) -> dict[str,torch.Tensor|tuple[int,int]|str]:
        boxes=[]; labels=[]; lp=self.label_dir/f'{stem}.txt'
        if lp.exists():
            for line in lp.read_text(encoding='utf-8').splitlines():
                parts=line.split()
                if len(parts)!=5: continue
                cls=int(float(parts[0])); xyxy=yolo_to_xyxy([float(v) for v in parts[1:]],w,h); xyxy=[xyxy[0]*sx,xyxy[1]*sy,xyxy[2]*sx,xyxy[3]*sy]
                if 0<=cls<self.nc and xyxy[2]>xyxy[0] and xyxy[3]>xyxy[1]: boxes.append(xyxy); labels.append(cls)
        bt=torch.as_tensor(boxes,dtype=torch.float32).reshape(-1,4); lt=torch.as_tensor(labels,dtype=torch.int64)
        area=(bt[:,2]-bt[:,0])*(bt[:,3]-bt[:,1]) if bt.numel() else torch.zeros((0,),dtype=torch.float32)
        return {'boxes':bt,'labels':lt,'image_id':torch.tensor([idx]),'orig_size':torch.tensor([h,w]),'area':area,'iscrowd':torch.zeros((bt.shape[0],),dtype=torch.int64),'stem':stem}
    def __getitem__(self, idx:int):
        stem=self.stems[idx]; vp=find_image(self.vi_dir,stem); ip=find_image(self.ir_dir,stem)
        with Image.open(vp) as vimg, Image.open(ip) as iimg:
            v=vimg.convert('RGB'); ir=iimg.convert('L').convert('RGB'); ow,oh=v.size
            v=v.resize((self.imgsz,self.imgsz),Image.BILINEAR); ir=ir.resize((self.imgsz,self.imgsz),Image.BILINEAR)
            vt, it = TF.to_tensor(v), TF.to_tensor(ir)
        target=self._target(stem,ow,oh,self.imgsz/ow,self.imgsz/oh,idx)
        target['vi_path']=str(vp); target['ir_path']=str(ip); target['label_path']=str(self.label_dir/f'{stem}.txt')
        if self.modality=='visible': return vt,target
        if self.modality=='infrared': return it,target
        if self.return_pair: return {'visible':vt,'infrared':it},target
        return torch.cat([vt,it],dim=0),target

def collate_fn(batch): return tuple(zip(*batch))
