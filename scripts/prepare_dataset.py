#!/usr/bin/env python
"""Step 4-5: KITTI -> YOLO conversion, per-object metadata, and seeded train/val/test split.

Original KITTI files are never modified. Writes:
  data/processed/labels/<id>.txt   YOLO labels (Car only)
  data/processed/images/<id>.png   symlinks to raw images (no 14GB copy)
  data/metadata/objects_metadata.csv
  data/splits/{train,val,test}.txt (+ *_ids.txt)
  configs/kitti_yolo.yaml          Ultralytics data config for fine-tuning
"""
import argparse
import os
import random
from pathlib import Path

import pandas as pd
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.kitti_parser import parse_label_file
from src.data.convert_kitti_to_yolo import image_size, kitti_to_yolo_lines, object_metadata_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--limit", type=int, default=0, help="process only N frames (smoke test)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / args.config))
    paths = cfg["paths"]
    img_dir = root / paths["raw_images_train"]
    lab_dir = root / paths["raw_labels_train"]
    yolo_lab = root / paths["yolo_labels"]
    yolo_img = root / paths["yolo_images"]
    meta_csv = root / paths["metadata_csv"]
    splits_dir = root / paths["splits_dir"]
    for d in (yolo_lab, yolo_img, meta_csv.parent, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    target = set(cfg["class_policy"]["target_classes"])
    name_to_idx = {v: k for k, v in cfg["names"].items()}

    ids = sorted(p.stem for p in lab_dir.glob("*.txt"))
    if args.limit:
        ids = ids[: args.limit]
    print(f"[prepare] {len(ids)} labeled frames")

    meta_rows = []
    for i, fid in enumerate(ids):
        img_path = img_dir / f"{fid}.png"
        w, h = image_size(img_path)
        objs = parse_label_file(lab_dir / f"{fid}.txt")
        (yolo_lab / f"{fid}.txt").write_text(
            "\n".join(kitti_to_yolo_lines(objs, w, h, target, name_to_idx)))
        link = yolo_img / f"{fid}.png"
        if not link.exists():
            os.symlink(img_path.resolve(), link)
        meta_rows.extend(object_metadata_rows(fid, objs, w, h))
        if (i + 1) % 1000 == 0:
            print(f"  ...{i + 1}/{len(ids)}")

    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    print(f"[prepare] metadata rows: {len(meta_rows)} -> {meta_csv}")

    # ---- seeded split ----
    seed = cfg["split"]["seed"]
    r = cfg["split"]["ratios"]
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_tr = int(n * r["train"])
    n_va = int(n * r["val"])
    parts = {"train": shuffled[:n_tr],
             "val": shuffled[n_tr:n_tr + n_va],
             "test": shuffled[n_tr + n_va:]}
    for name, lst in parts.items():
        (splits_dir / f"{name}_ids.txt").write_text("\n".join(sorted(lst)))
        (splits_dir / f"{name}.txt").write_text(
            "\n".join(str((yolo_img / f"{fid}.png").resolve()) for fid in sorted(lst)))
        print(f"[split] {name}: {len(lst)} frames")

    # ---- Ultralytics data config (Experiment B) ----
    data_yaml = {
        "path": str((root / "data" / "processed").resolve()),
        "train": str((splits_dir / "train.txt").resolve()),
        "val": str((splits_dir / "val.txt").resolve()),
        "test": str((splits_dir / "test.txt").resolve()),
        "names": {int(k): v for k, v in cfg["names"].items()},
    }
    with open(root / "configs" / "kitti_yolo.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    print(f"[prepare] wrote configs/kitti_yolo.yaml (seed={seed}, method={cfg['split']['method']})")


if __name__ == "__main__":
    main()
