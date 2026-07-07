#!/usr/bin/env python3
"""Check M3FD_Detection visible/infrared/YOLO-label structure."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NC = 6


def iter_images(directory: Path) -> dict[str, Path]:
    if not directory.exists():
        print(f"ERROR: missing directory: {directory}")
        return {}
    images = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
        rel = path.relative_to(directory).with_suffix("").as_posix()
        if rel in images:
            print(f"WARNING: duplicate image stem under {directory}: {rel}")
        images[rel] = path
    return images


def iter_labels(directory: Path) -> dict[str, Path]:
    if not directory.exists():
        print(f"ERROR: missing directory: {directory}")
        return {}
    return {p.relative_to(directory).with_suffix("").as_posix(): p for p in sorted(directory.rglob("*.txt")) if p.is_file()}


def check_label(path: Path, class_counts: Counter[int]) -> None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1").strip()
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            print(f"WARNING: {path}:{line_no}: expected YOLO 5 columns, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0])); coords = [float(v) for v in parts[1:]]
        except ValueError:
            print(f"WARNING: {path}:{line_no}: non-numeric YOLO row: {line}")
            continue
        if cls < 0 or cls >= NC:
            print(f"WARNING: {path}:{line_no}: class_id {cls} outside 0-{NC-1}")
        else:
            class_counts[cls] += 1
        if any(v < 0.0 or v > 1.0 for v in coords):
            print(f"WARNING: {path}:{line_no}: normalized coords outside [0,1]: {coords}")
        if coords[2] <= 0 or coords[3] <= 0:
            print(f"WARNING: {path}:{line_no}: non-positive width/height: {coords[2:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check M3FD_Detection dataset structure.")
    parser.add_argument("--root", default="/home/jinlei/database/M3FD")
    args = parser.parse_args()
    root = Path(args.root).expanduser()
    vi, ir, labels, meta = root / "vi", root / "ir", root / "labels", root / "meta"
    vi_images, ir_images, label_files = iter_images(vi), iter_images(ir), iter_labels(labels)
    print(f"root: {root}")
    print(f"visible images: {len(vi_images)}")
    print(f"infrared images: {len(ir_images)}")
    print(f"label txt files: {len(label_files)}")
    print(f"meta directory: {meta} ({'exists' if meta.exists() else 'missing'})")
    for name in ("train.txt", "val.txt", "test.txt"):
        candidates = [root / name, meta / name]
        found = [str(p) for p in candidates if p.exists()]
        print(f"split {name}: {', '.join(found) if found else 'not found'}")
    vi_stems, ir_stems, label_stems = set(vi_images), set(ir_images), set(label_files)
    missing_ir, missing_vi = sorted(vi_stems - ir_stems), sorted(ir_stems - vi_stems)
    if missing_ir: print(f"WARNING: {len(missing_ir)} visible samples missing infrared match; first5={missing_ir[:5]}")
    if missing_vi: print(f"WARNING: {len(missing_vi)} infrared samples missing visible match; first5={missing_vi[:5]}")
    paired = vi_stems & ir_stems
    missing_labels = sorted(paired - label_stems)
    extra_labels = sorted(label_stems - paired)
    if missing_labels: print(f"WARNING: {len(missing_labels)} paired samples missing labels; first5={missing_labels[:5]}")
    if extra_labels: print(f"WARNING: {len(extra_labels)} labels without paired vi/ir sample; first5={extra_labels[:5]}")
    counts: Counter[int] = Counter()
    for stem in sorted(label_stems & paired):
        check_label(label_files[stem], counts)
    print("class object counts:")
    names = {0:"people",1:"car",2:"bus",3:"motorcycle",4:"lamp",5:"truck"}
    for cid in range(NC):
        print(f"  {cid} {names[cid]}: {counts[cid]}")
    print("first 5 paired samples:")
    for stem in sorted(paired)[:5]:
        print(f"  stem={stem}\n    vi={vi_images[stem]}\n    ir={ir_images[stem]}\n    label={label_files.get(stem, labels / (stem + '.txt'))}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
