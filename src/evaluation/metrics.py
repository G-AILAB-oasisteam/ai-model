"""Precision/Recall/F1 at an operating point, PR curve, and COCO 101-point AP.

True Negatives are intentionally NOT computed (undefined for detection); no accuracy metric.
"""
from __future__ import annotations
import numpy as np


def ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style AP: mean over 101 recall thresholds of max precision at recall>=t."""
    if len(recall) == 0:
        return 0.0
    recall = np.asarray(recall, float)
    precision = np.asarray(precision, float)
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        mask = recall >= t
        ap += (precision[mask].max() if mask.any() else 0.0)
    return float(ap / 101.0)


def pr_curve_and_ap(scores, tp_flags, n_gt):
    """scores/tp_flags for NON-ignored predictions (sorted internally by desc score)."""
    scores = np.asarray(scores, float)
    tp_flags = np.asarray(tp_flags, float)
    if n_gt == 0:
        return np.array([]), np.array([]), float("nan")
    if len(scores) == 0:
        return np.array([0.0]), np.array([0.0]), 0.0
    order = np.argsort(-scores)
    tp = tp_flags[order]
    fp = 1.0 - tp
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    return precision, recall, ap_101(recall, precision)


def prf_at_threshold(scores, tp_flags, n_gt, conf):
    """Counts + P/R/F1/MissRate at a confidence operating point (fixed-IoU tp_flags)."""
    scores = np.asarray(scores, float)
    tp = np.asarray(tp_flags, float).astype(bool)
    sel = scores >= conf
    TP = int(tp[sel].sum())
    FP = int((~tp[sel]).sum())
    FN = int(n_gt - TP)
    prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec = TP / n_gt if n_gt > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"conf": float(conf), "TP": TP, "FP": FP, "FN": FN,
            "precision": prec, "recall": rec, "f1": f1, "miss_rate": 1.0 - rec}
