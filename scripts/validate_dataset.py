#!/usr/bin/env python
"""Step 2 (Issue #10) — Dataset path/integrity/split validation (no training)."""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    dcfg = yaml.safe_load(open(ROOT / "configs/dataset.yaml"))
    p = dcfg["paths"]
    img = ROOT / p["raw_images_train"]; lab = ROOT / p["raw_labels_train"]
    yimg = ROOT / p["yolo_images"]; ylab = ROOT / p["yolo_labels"]
    ok = True
    n_img = len([p for p in img.glob("*.png") if not p.name.startswith("._")]) if img.exists() else 0
    n_lab = len([p for p in lab.glob("*.txt") if not p.name.startswith("._")]) if lab.exists() else 0
    n_yl = len([p for p in ylab.glob("*.txt") if not p.name.startswith("._")]) if ylab.exists() else 0
    print(f"raw images : {n_img}  ({img})")
    print(f"raw labels : {n_lab}  ({lab})")
    print(f"yolo labels: {n_yl}  ({ylab})")
    if n_img == 0 or n_lab == 0:
        print("ERROR: raw KITTI images/labels missing. Upload data/ (see docs/RUNPOD.md)."); ok = False
    if n_yl == 0:
        print("WARN: YOLO labels not built. Run: python scripts/prepare_dataset.py")
    for s in ("train", "val", "test"):
        f = ROOT / p["splits_dir"] / f"{s}_ids.txt"
        n = len(f.read_text().split()) if f.exists() else 0
        print(f"split {s:5s}: {n} ids  ({'ok' if n else 'MISSING - run prepare_dataset.py'})")
        ok = ok and n > 0
        if n:
            paths = (f.parent / f"{s}.txt").read_text().splitlines()
            ids = f.read_text().split()
            expected = [str(yimg / f"{fid}.png") for fid in ids]
            if paths != expected:
                print(f"ERROR: {s} image paths must preserve /images/ for label lookup")
                ok = False
            labels = [ylab / f"{fid}.txt" for fid in ids]
            if not all(x.is_file() for x in labels) or not any(x.stat().st_size for x in labels):
                print(f"ERROR: {s} labels missing or all empty")
                ok = False
    ky = ROOT / "configs/kitti_yolo.yaml"
    print(f"data config: {'present' if ky.exists() else 'MISSING - run prepare_dataset.py'}  ({ky})")
    print("RESULT:", "OK" if ok and ky.exists() else "INCOMPLETE")
    sys.exit(0 if ok and ky.exists() else 1)


if __name__ == "__main__":
    main()
