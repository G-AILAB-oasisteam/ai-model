"""Occlusion-level performance (Section 4.2) with a correct ignore policy.

Recall-type metrics use the single global matching (per-GT detected flag at operating conf).
Per-level AP re-runs matching so that cars of OTHER occlusion levels (and Van/DontCare) are
IGNORED rather than counted as false positives for the level under evaluation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .matching import match_one_to_one
from .metrics import pr_curve_and_ap

GROUPS = {
    "Non-Occluded (L0)": {0},
    "Partially Occluded (L1)": {1},
    "Largely Occluded (L2)": {2},
    "All Occluded (L1+L2)": {1, 2},
}


def group_recall_stats(gt_df: pd.DataFrame, groups=GROUPS) -> pd.DataFrame:
    """gt_df columns: occlusion, detected(bool), matched_iou, matched_score."""
    rows = []
    for name, levels in groups.items():
        sub = gt_df[gt_df["occlusion"].isin(levels)]
        n = len(sub)
        tp = int(sub["detected"].sum())
        fn = n - tp
        det = sub[sub["detected"]]
        rows.append({
            "group": name, "gt_count": n, "tp": tp, "fn": fn,
            "recall": (tp / n) if n else float("nan"),
            "miss_rate": (1 - tp / n) if n else float("nan"),
            "avg_detection_confidence": float(det["matched_score"].mean()) if tp else float("nan"),
            "avg_matched_iou": float(det["matched_iou"].mean()) if tp else float("nan"),
        })
    return pd.DataFrame(rows)


def per_level_ap(per_image, level, iou_thr=0.5, ignore_iou_thr=0.5):
    """per_image: list of dicts with keys:
         car_boxes (N,4), car_occ (N,), ignore_boxes (M,4) [Van+DontCare],
         pred_boxes (P,4), pred_scores (P,)  [car predictions at low floor].
    Cars whose occlusion != `level` are added to the ignore set for this level's AP."""
    all_scores, all_tp, n_gt = [], [], 0
    for im in per_image:
        car_boxes = np.asarray(im["car_boxes"], float).reshape(-1, 4)
        occ = np.asarray(im["car_occ"])
        is_level = occ == level
        eval_gt = car_boxes[is_level]
        other_cars = car_boxes[~is_level]
        ignore_gt = np.vstack([np.asarray(im["ignore_boxes"], float).reshape(-1, 4), other_cars]) \
            if (len(im["ignore_boxes"]) or len(other_cars)) else np.zeros((0, 4))
        n_gt += len(eval_gt)
        if len(im["pred_boxes"]) == 0:
            continue
        r = match_one_to_one(im["pred_boxes"], im["pred_scores"], eval_gt, ignore_gt,
                             iou_thr, ignore_iou_thr)
        keep = r["pred_label"] != "ignore"
        scores = np.asarray(im["pred_scores"], float)[keep]
        tp = (r["pred_label"][keep] == "tp").astype(float)
        all_scores.extend(scores.tolist())
        all_tp.extend(tp.tolist())
    _, _, ap = pr_curve_and_ap(all_scores, all_tp, n_gt)
    return {"level": level, "gt_count": n_gt, "ap50": ap}
