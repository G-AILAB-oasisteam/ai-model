"""Geometry + one-to-one greedy matching with a KITTI-style ignore policy.

Matching rule (prevents wrong FP/FN from class mapping):
  - predictions sorted by DESCENDING score
  - each prediction matched to the highest-IoU still-unused EVALUATION GT; if IoU>=iou_thr => TP
  - else if it overlaps an IGNORE GT (Van/DontCare) with IoU>=ignore_iou_thr => IGNORED (not FP)
  - else => FP
  - unmatched evaluation GT => FN
Each GT and each prediction is used at most once (one-to-one).
"""
from __future__ import annotations
import numpy as np


def iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ba = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = aa[:, None] + ba[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def pairwise_iou(boxes) -> np.ndarray:
    return iou_matrix(boxes, boxes)


def match_one_to_one(pred_boxes, pred_scores, eval_gt, ignore_gt,
                     iou_thr=0.5, ignore_iou_thr=0.5) -> dict:
    pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, float).reshape(-1)
    eval_gt = np.asarray(eval_gt, float).reshape(-1, 4)
    ignore_gt = np.asarray(ignore_gt, float).reshape(-1, 4)
    P, G = len(pred_boxes), len(eval_gt)

    iou_pg = iou_matrix(pred_boxes, eval_gt) if (P and G) else np.zeros((P, G))
    iou_pi = iou_matrix(pred_boxes, ignore_gt) if (P and len(ignore_gt)) else np.zeros((P, 0))

    gt_used = np.zeros(G, dtype=bool)
    pred_label = np.array(["fp"] * P, dtype=object)
    pred_match_gt = np.full(P, -1, dtype=int)
    pred_match_iou = np.zeros(P)
    gt_match_pred = np.full(G, -1, dtype=int)
    gt_match_iou = np.zeros(G)

    order = np.argsort(-pred_scores) if P else np.array([], dtype=int)
    for pi in order:
        pi = int(pi)
        best, gj = -1.0, -1
        if G:
            ious = iou_pg[pi].copy()
            ious[gt_used] = -1.0
            gj = int(np.argmax(ious))
            best = float(ious[gj])
        if best >= iou_thr:
            gt_used[gj] = True
            pred_label[pi] = "tp"
            pred_match_gt[pi] = gj
            pred_match_iou[pi] = best
            gt_match_pred[gj] = pi
            gt_match_iou[gj] = best
        elif iou_pi.shape[1] and float(iou_pi[pi].max()) >= ignore_iou_thr:
            pred_label[pi] = "ignore"
            pred_match_iou[pi] = float(iou_pi[pi].max())
        else:
            pred_label[pi] = "fp"

    return {
        "pred_label": pred_label,
        "pred_match_gt": pred_match_gt,
        "pred_match_iou": pred_match_iou,
        "gt_match_pred": gt_match_pred,
        "gt_match_iou": gt_match_iou,
        "fn_gt_idx": [int(i) for i in np.where(~gt_used)[0]],
        "fp_idx": [i for i in range(P) if pred_label[i] == "fp"],
        "ignored_idx": [i for i in range(P) if pred_label[i] == "ignore"],
    }
