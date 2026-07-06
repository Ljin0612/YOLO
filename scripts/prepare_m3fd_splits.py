#!/usr/bin/env python3
"""Create reproducible M3FD train/val/test splits when no official split exists."""
from __future__ import annotations
import argparse, random
from pathlib import Path
IMAGE_SUFFIXES={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}

def stems(d: Path) -> set[str]:
    return {p.relative_to(d).with_suffix("").as_posix() for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}

def main() -> int:
    p=argparse.ArgumentParser(description="Prepare M3FD meta split txt files."); p.add_argument('--root',default='/home/jinlei/database/M3FD'); p.add_argument('--seed',type=int,default=0); p.add_argument('--overwrite',action='store_true'); a=p.parse_args()
    root=Path(a.root).expanduser(); meta=root/'meta'; meta.mkdir(parents=True,exist_ok=True)
    official=[root/x for x in ('train.txt','val.txt','test.txt')] + [meta/x for x in ('train.txt','val.txt','test.txt')]
    existing=[x for x in official if x.exists()]
    target=[meta/'train.txt',meta/'val.txt',meta/'test.txt']
    if existing and not a.overwrite and all(t.exists() for t in target):
        print('Existing split files found; keeping them. Use --overwrite to regenerate.'); [print(f'  {t}: {sum(1 for _ in t.open(encoding="utf-8"))} lines') for t in target]; return 0
    vi,ir=root/'vi',root/'ir'; common=sorted(stems(vi)&stems(ir))
    if not common: raise SystemExit(f'No paired vi/ir samples found under {vi} and {ir}')
    rng=random.Random(a.seed); rng.shuffle(common); n=len(common); n_train=int(n*0.8); n_val=int(n*0.1)
    splits={'train':common[:n_train],'val':common[n_train:n_train+n_val],'test':common[n_train+n_val:]}
    for name,items in splits.items():
        (meta/f'{name}.txt').write_text('\n'.join(items)+'\n',encoding='utf-8')
        print(f'wrote {meta/f"{name}.txt"}: {len(items)} samples')
    return 0
if __name__=='__main__': raise SystemExit(main())
