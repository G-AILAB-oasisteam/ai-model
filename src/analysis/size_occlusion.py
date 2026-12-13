"""Issue #13 — Size x Occlusion cross analysis.

Per (bbox-height bin x occlusion level) group: GT count, Recall (at operating conf), and AP
(subset AP with ignore of all other-group cars + Van/DontCare, so they are neither TP nor FP).
NOTE: controlling for size is a statistical control, NOT proof of a causal occlusion effect.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.evaluation.matching import match_one_to_one
from src.evaluation.metrics import pr_curve_and_ap

HEIGHT_BINS = [(0, 25, "<25px"), (25, 40, "25-40px"), (40, 70, "40-70px"), (70, 1e9, ">=70px")]


def height_bin(h: float) -> str:
    for lo, hi, name in HEIGHT_BINS:
        if lo <= h < hi:
            return name
    return ">=70px"


def _image_arrays(meta_img, ignore_types):
    cars = meta_img[meta_img["type"] == "Car"]
    cb = cars[["x1", "y1", "x2", "y2"]].to_numpy(float)
    occ = cars["occlusion"].to_numpy(int)
    hb = np.array([height_bin(b[3] - b[1]) for b in cb]) if len(cb) else np.array([])
    ign = meta_img[meta_img["type"].isin(ignore_types)][["x1", "y1", "x2", "y2"]].to_numpy(float)
    return cb, occ, hb, ign


def compute(preds, meta, ids, ignore_types, conf, iou_thr, ign_iou, occ_levels=(0, 1, 2)):
    # Recall pass (operating conf) tagging each GT car by (hbin, occ)
    detected_tag = []  # (hbin, occ, detected)
    cache = {}
    for fid in ids:
        mi = meta[meta["image_id"] == fid]
        cb, occ, hb, ign = _image_arrays(mi, ignore_types)
        cache[fid] = (cb, occ, hb, ign)
        p = preds[fid]; m = p["car_conf"] >= conf
        r = match_one_to_one(p["car_boxes"][m], p["car_conf"][m], cb, ign, iou_thr, ign_iou)
        det = r["gt_match_pred"] >= 0
        for i in range(len(cb)):
            if occ[i] in occ_levels:
                detected_tag.append((hb[i], int(occ[i]), bool(det[i])))
    rec_df = pd.DataFrame(detected_tag, columns=["hbin", "occ", "detected"])

    # AP pass per (hbin, occ) group: eval=group cars, ignore=other cars + Van/DontCare
    order = [b[2] for b in HEIGHT_BINS]
    rows = []
    for hb_name in order:
        for occ in occ_levels:
            scores, tps, n_gt = [], [], 0
            for fid in ids:
                cb, occ_arr, hb_arr, ign = cache[fid]
                if len(cb) == 0:
                    continue
                sel = (hb_arr == hb_name) & (occ_arr == occ)
                eval_gt = cb[sel]; other = cb[~sel]
                ignore_gt = np.vstack([ign, other]) if (len(ign) or len(other)) else np.zeros((0, 4))
                n_gt += len(eval_gt)
                p = preds[fid]
                if len(p["car_boxes"]) == 0:
                    continue
                r = match_one_to_one(p["car_boxes"], p["car_conf"], eval_gt, ignore_gt, iou_thr, ign_iou)
                keep = r["pred_label"] != "ignore"
                scores.extend(np.asarray(p["car_conf"])[keep].tolist())
                tps.extend((r["pred_label"][keep] == "tp").astype(float).tolist())
            sub = rec_df[(rec_df.hbin == hb_name) & (rec_df.occ == occ)]
            n = len(sub); tp = int(sub.detected.sum())
            ap = pr_curve_and_ap(scores, tps, n_gt)[2] if n_gt else float("nan")
            rows.append({"height_bin": hb_name, "occlusion": occ, "gt_count": n,
                         "recall": round(tp / n, 4) if n else float("nan"),
                         "ap50": round(ap, 4) if n_gt else float("nan")})
    return pd.DataFrame(rows), rec_df
