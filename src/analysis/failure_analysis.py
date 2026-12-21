"""Stepwise Baseline Failure Analysis (Section 6.1).

Each MISSED GT car (unmatched at operating confidence) gets exactly ONE primary failure
type, by this precedence. Candidate reasoning uses PRE-NMS car candidates (down to the
candidate floor) so "low confidence" vs "NMS suppression" vs "localization" follow the spec:

  1 merge_like          a surviving car prediction (>=conf) covers this GT but is assigned
                        to a DIFFERENT GT  (one box swallowing two cars)
  2 classification      a truck/bus prediction (>=conf) overlaps the GT (IoU>=iou_thr)
  3 nms_suppression     a pre-NMS car candidate with score>=conf AND IoU>=iou_thr existed,
                        yet the GT is still missed => it was removed by NMS (not merge)
  4 low_confidence      a well-localized pre-NMS candidate (IoU>=iou_thr) exists but its best
                        score < conf  (would be filtered by the confidence threshold)
  5 localization        a candidate exists only with loc_low <= IoU < iou_thr (mislocalized)
  6 detection_candidate no car candidate overlaps the GT at all (IoU<loc_low everywhere)
"""
from __future__ import annotations
import numpy as np
from src.evaluation.matching import iou_matrix

FAILURE_TYPES = ["merge_like", "classification", "nms_suppression",
                 "low_confidence", "localization", "detection_candidate"]


def classify_missed_cars(gt_boxes, missed_idx, car_pred_match_gt,
                         car_post_boxes, car_post_conf,
                         veh_post_boxes, veh_post_conf,
                         cand_boxes, cand_conf,
                         conf, iou_thr=0.5, loc_low=0.1):
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    car_post_boxes = np.asarray(car_post_boxes, float).reshape(-1, 4)
    car_post_conf = np.asarray(car_post_conf, float)
    veh_post_boxes = np.asarray(veh_post_boxes, float).reshape(-1, 4)
    # Public helper may also receive unfiltered truck/bus detections.
    veh_post_boxes = veh_post_boxes[np.asarray(veh_post_conf, float).reshape(-1) >= conf]
    cand_boxes = np.asarray(cand_boxes, float).reshape(-1, 4)
    cand_conf = np.asarray(cand_conf, float)
    car_op = car_post_conf >= conf

    out = {}
    for g in missed_idx:
        gb = gt_boxes[g:g + 1]

        # merge: operating car pred covers g but assigned elsewhere
        iou_post = iou_matrix(gb, car_post_boxes)[0] if len(car_post_boxes) else np.zeros(0)
        merge = False
        if len(iou_post):
            cand_pi = np.where((iou_post >= iou_thr) & car_op)[0]
            for pi in cand_pi:
                tgt = car_pred_match_gt[pi]
                if tgt != -1 and tgt != g:
                    merge = True
                    break

        # classification: truck/bus over g
        iou_veh = iou_matrix(gb, veh_post_boxes)[0] if len(veh_post_boxes) else np.zeros(0)
        cls_fail = bool((iou_veh >= iou_thr).any()) if len(iou_veh) else False

        # pre-NMS candidate localization bands
        iou_cand = iou_matrix(gb, cand_boxes)[0] if len(cand_boxes) else np.zeros(0)
        strong = (iou_cand >= iou_thr) if len(iou_cand) else np.zeros(0, bool)
        weak = ((iou_cand >= loc_low) & (iou_cand < iou_thr)) if len(iou_cand) else np.zeros(0, bool)
        strong_conf = float(cand_conf[strong].max()) if strong.any() else -1.0
        weak_conf = float(cand_conf[weak].max()) if weak.any() else -1.0

        if merge:
            t = "merge_like"
        elif cls_fail:
            t = "classification"
        elif strong.any() and strong_conf >= conf:
            t = "nms_suppression"
        elif strong.any():
            t = "low_confidence"
        elif weak.any():
            t = "localization"
        else:
            t = "detection_candidate"

        out[g] = {
            "type": t,
            "best_cand_iou": float(iou_cand.max()) if len(iou_cand) else 0.0,
            "best_strong_conf": strong_conf,
            "best_weak_conf": weak_conf,
        }
    return out
