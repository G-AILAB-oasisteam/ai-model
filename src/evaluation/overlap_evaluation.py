"""Vehicle-vs-vehicle overlap analysis (Section 5).

Pairs of GT Car boxes are binned by their mutual IoU. For each pair we record whether
BOTH / ONE / NONE were independently detected (via one-to-one matching), and we separate
a genuine single miss from a *suspected merge* (one prediction covering both cars).
"""
from __future__ import annotations
import numpy as np
from .matching import pairwise_iou, iou_matrix

BIN_EDGES = [(0.0, 0.0, "IoU=0"),
             (0.0, 0.1, "0<IoU<0.1"),
             (0.1, 0.3, "0.1<=IoU<0.3"),
             (0.3, 0.5, "0.3<=IoU<0.5"),
             (0.5, 1.01, "IoU>=0.5")]


def bin_label(iou: float) -> str:
    if iou <= 0.0:
        return "IoU=0"
    if iou < 0.1:
        return "0<IoU<0.1"
    if iou < 0.3:
        return "0.1<=IoU<0.3"
    if iou < 0.5:
        return "0.3<=IoU<0.5"
    return "IoU>=0.5"


def analyze_image_pairs(car_boxes, gt_match_pred_idx, pred_boxes,
                        merge_iou=0.5):
    """Yield one record per GT car pair within an image.

    car_boxes: (N,4) GT car boxes.
    gt_match_pred_idx: length-N int array; >=0 => that car was detected (matched pred index).
    pred_boxes: (P,4) post-NMS car predictions at the operating confidence.
    """
    car_boxes = np.asarray(car_boxes, float).reshape(-1, 4)
    n = len(car_boxes)
    if n < 2:
        return []
    M = pairwise_iou(car_boxes)
    detected = np.asarray(gt_match_pred_idx) >= 0
    pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
    records = []
    for i in range(n):
        for j in range(i + 1, n):
            iou = float(M[i, j])
            di, dj = bool(detected[i]), bool(detected[j])
            n_det = int(di) + int(dj)
            outcome = {2: "both", 1: "one", 0: "none"}[n_det]
            # suspected merge: a single prediction overlaps BOTH GTs >= merge_iou
            merge = False
            if len(pred_boxes):
                oi = iou_matrix(pred_boxes, car_boxes[[i, j]])  # (P,2)
                merge = bool(((oi[:, 0] >= merge_iou) & (oi[:, 1] >= merge_iou)).any())
            records.append({
                "iou": iou, "bin": bin_label(iou), "outcome": outcome,
                "detected_i": di, "detected_j": dj, "merge_suspect": merge,
            })
    return records
