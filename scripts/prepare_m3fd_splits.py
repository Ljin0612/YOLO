#!/usr/bin/env python3
"""Create reproducible M3FD train/val/test splits when no official split exists."""
from __future__ import annotations
import argparse, random
from pathlib import Path
IMAGE_SUFFIXES={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}

def stems(d: Path) -> set[str]:
    return {p.relative_to(d).with_suffix("").as_posix() for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}

def _count_lines(path: Path) -> int:
    return sum(1 for _ in path.open(encoding="utf-8"))


def _write_normal_splits(root: Path, meta: Path, seed: int) -> None:
    vi,ir=root/'vi',root/'ir'; common=sorted(stems(vi)&stems(ir))
    if not common: raise SystemExit(f'No paired vi/ir samples found under {vi} and {ir}')
    rng=random.Random(seed); rng.shuffle(common); n=len(common); n_train=int(n*0.8); n_val=int(n*0.1)
    splits={'train':common[:n_train],'val':common[n_train:n_train+n_val],'test':common[n_train+n_val:]}
    for name,items in splits.items():
        (meta/f'{name}.txt').write_text('\n'.join(items)+'\n',encoding='utf-8')
        print(f'wrote {meta/f"{name}.txt"}: {len(items)} samples')


def _write_smoke_splits(meta: Path, smoke_train: int, smoke_val: int, smoke_test: int) -> None:
    sizes={'train':smoke_train,'val':smoke_val,'test':smoke_test}
    for name,limit in sizes.items():
        src=meta/f'{name}.txt'; dst=meta/f'smoke_{name}.txt'
        items=[line.strip() for line in src.read_text(encoding='utf-8').splitlines() if line.strip()]
        smoke_items=items[:max(0, limit)]
        dst.write_text('\n'.join(smoke_items)+('\n' if smoke_items else ''),encoding='utf-8')
        print(f'wrote {dst}: {len(smoke_items)} samples')


def main() -> int:
    p=argparse.ArgumentParser(description="Prepare M3FD meta split txt files."); p.add_argument('--root',default='/home/jinlei/database/M3FD'); p.add_argument('--seed',type=int,default=0); p.add_argument('--overwrite',action='store_true'); p.add_argument('--make-smoke',action='store_true'); p.add_argument('--smoke-train',type=int,default=20); p.add_argument('--smoke-val',type=int,default=10); p.add_argument('--smoke-test',type=int,default=10); a=p.parse_args()
    root=Path(a.root).expanduser(); meta=root/'meta'; meta.mkdir(parents=True,exist_ok=True)
    target=[meta/'train.txt',meta/'val.txt',meta/'test.txt']
    existing=[x for x in ([root/n for n in ('train.txt','val.txt','test.txt')] + target) if x.exists()]
    if existing and not a.overwrite and all(t.exists() for t in target):
        print('Existing split files found; keeping them. Use --overwrite to regenerate.'); [print(f'  {t}: {_count_lines(t)} lines') for t in target]
    else:
        _write_normal_splits(root, meta, a.seed)
    if a.make_smoke:
        _write_smoke_splits(meta, a.smoke_train, a.smoke_val, a.smoke_test)
    return 0
if __name__=='__main__': raise SystemExit(main())
