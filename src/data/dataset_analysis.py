"""Dataset statistics for Section 3.1 (operates on the per-object metadata table)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.evaluation.matching import pairwise_iou


def per_class_counts(meta: pd.DataFrame) -> pd.Series:
    return meta["type"].value_counts()


def occlusion_distribution(meta: pd.DataFrame, target="Car") -> pd.DataFrame:
    cars = meta[meta["type"] == target]
    dist = cars["occlusion"].value_counts().sort_index()
    total = len(cars)
    return pd.DataFrame({
        "occlusion": dist.index,
        "count": dist.values,
        "ratio": (dist.values / total) if total else np.zeros(len(dist)),
    })


def truncation_distribution(meta: pd.DataFrame, target="Car", bins=10) -> pd.DataFrame:
    cars = meta[meta["type"] == target]
    cats = pd.cut(cars["truncation"], bins=np.linspace(0, 1.0, bins + 1), include_lowest=True)
    g = cars.groupby(cats, observed=False).size()
    return pd.DataFrame({"truncation_bin": g.index.astype(str), "count": g.values})


def cars_per_image(meta: pd.DataFrame, all_image_ids, target="Car") -> pd.Series:
    cars = meta[meta["type"] == target]
    counts = cars.groupby("image_id").size()
    return counts.reindex(all_image_ids, fill_value=0)


def car_pair_ious(meta: pd.DataFrame, target="Car"):
    """Return (list_of_pairwise_ious, n_images_with_overlap, n_images_with_cars)."""
    cars = meta[meta["type"] == target]
    ious, imgs_overlap, imgs_with_cars = [], 0, 0
    for _img, grp in cars.groupby("image_id"):
        if len(grp) < 2:
            if len(grp) >= 1:
                imgs_with_cars += 1
            continue
        imgs_with_cars += 1
        boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(float)
        M = pairwise_iou(boxes)
        iu = M[np.triu_indices(len(boxes), k=1)]
        ious.extend(iu.tolist())
        if (iu > 0).any():
            imgs_overlap += 1
    return ious, imgs_overlap, imgs_with_cars
