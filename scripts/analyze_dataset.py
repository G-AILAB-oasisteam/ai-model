#!/usr/bin/env python
"""Step 3: dataset statistics + distribution plots (Sections 3.1 / 8)."""
import argparse
from pathlib import Path
import sys
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import dataset_analysis as da
from src.visualization import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--out", default="experiments/yolo11n_baseline")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / args.config))
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(root / cfg["paths"]["metadata_csv"], dtype={"image_id": str})
    meta["image_id"] = meta["image_id"].str.zfill(6)
    all_ids = sorted(meta["image_id"].unique())

    # ---- per-class counts ----
    pcc = da.per_class_counts(meta)
    # ---- occlusion distribution for Car ----
    occ = da.occlusion_distribution(meta, "Car")
    occ.to_csv(out / "occlusion_distribution.csv", index=False)
    # ---- overlap stats ----
    ious, imgs_overlap, imgs_with_cars = da.car_pair_ious(meta, "Car")
    cpi = da.cars_per_image(meta, all_ids, "Car")

    cars = meta[meta["type"] == "Car"]
    stats = {
        "total_images": len(all_ids),
        "total_objects": int(len(meta)),
        "car_objects": int(len(cars)),
        "images_with_cars": int(imgs_with_cars),
        "images_with_car_overlap(IoU>0)": int(imgs_overlap),
        "ratio_images_with_car_overlap": round(imgs_overlap / max(1, len(all_ids)), 4),
        "car_pairs_total": int(len(ious)),
        "car_pairs_overlapping(IoU>0)": int(sum(1 for v in ious if v > 0)),
        "mean_cars_per_image": round(float(cpi.mean()), 3),
        "max_cars_per_image": int(cpi.max()),
        "car_bbox_area_median_px2": round(float(cars["bbox_area"].median()), 1),
        "car_bbox_area_mean_px2": round(float(cars["bbox_area"].mean()), 1),
    }
    for cls, n in pcc.items():
        stats[f"class_count_{cls}"] = int(n)
    # occlusion counts (0,1,2,3)
    for _, r in occ.iterrows():
        stats[f"car_occ_{int(r['occlusion'])}_count"] = int(r["count"])
        stats[f"car_occ_{int(r['occlusion'])}_ratio"] = round(float(r["ratio"]), 4)
    pd.DataFrame([stats]).T.rename(columns={0: "value"}).to_csv(out / "dataset_statistics.csv")

    # ---- plots ----
    lvl = {int(r["occlusion"]): int(r["count"]) for _, r in occ.iterrows() if r["occlusion"] >= 0}
    plots.occlusion_distribution(lvl, out / "fig_occlusion_distribution")
    plots.bbox_iou_distribution(ious, out / "fig_bbox_iou_distribution")

    print("=== Dataset statistics ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"[analyze] wrote dataset_statistics.csv, occlusion_distribution.csv + figures to {out}")


if __name__ == "__main__":
    main()
