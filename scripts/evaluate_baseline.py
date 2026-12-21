#!/usr/bin/env python
"""Step 8-12 (Experiment A evaluation): overall + occlusion + overlap + failure analysis,
publication figures, per-object CSV, qualitative visualizations, and baseline_report.md.

Uses a KITTI ignore policy (Van/DontCare neutral for Car) and strict one-to-one matching.
"""
import argparse
import pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.matching import match_one_to_one, pairwise_iou, iou_matrix
from src.evaluation.metrics import pr_curve_and_ap, prf_at_threshold
from src.evaluation.occlusion_evaluation import group_recall_stats, per_level_ap, GROUPS
from src.evaluation.overlap_evaluation import analyze_image_pairs
from src.analysis.failure_analysis import classify_missed_cars, FAILURE_TYPES
from src.visualization import plots
from src.visualization.detection_visualizer import visualize, LEGEND
import cv2


def load(root, dcfg, bcfg, split):
    meta = pd.read_csv(root / dcfg["paths"]["metadata_csv"], dtype={"image_id": str})
    meta["image_id"] = meta["image_id"].str.zfill(6)
    ids = (root / dcfg["paths"]["splits_dir"] / f"{split}_ids.txt").read_text().split()
    with open(root / bcfg["experiment"]["out_dir"] / f"predictions_{split}.pkl", "rb") as f:
        preds = pickle.load(f)
    if set(ids) != set(preds) or len(ids) != len(preds):
        raise ValueError("Prediction cache does not cover the exact evaluation split")
    return meta, ids, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--baseline-config", default="configs/baseline.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--viz", type=int, default=2, help="qualitative images per category")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    dcfg = yaml.safe_load(open(root / args.dataset_config))
    bcfg = yaml.safe_load(open(root / args.baseline_config))
    ev = bcfg["evaluation"]
    conf = bcfg["inference"]["conf_threshold"]
    iou_thr = ev["tp_iou_threshold"]
    ign_iou = ev["ignore_iou_threshold"]
    loc_low = ev["localization_iou_low"]
    out = root / bcfg["experiment"]["out_dir"]
    img_dir = root / dcfg["paths"]["raw_images_train"]
    ignore_types = set(dcfg["class_policy"]["ignore_classes"])
    car_coco = bcfg["coco_mapping"]["car_class_id"]

    meta, ids, preds = load(root, dcfg, bcfg, args.split)
    print(f"[eval] split={args.split} frames={len(ids)} conf={conf} iou={iou_thr}")

    # accumulators
    scores_floor, tp_floor = [], []       # for AP@0.5 and conf-F1 sweep
    n_gt = 0
    TP_op = FP_op = 0
    per_obj = []                          # per-car-GT records
    per_image_level = []                  # for per-level AP
    pair_records = []
    viz_cache = {}                        # fid -> rendering data
    fail_counter = {t: 0 for t in FAILURE_TYPES}

    for fid in ids:
        rows = meta[meta["image_id"] == fid]
        cars = rows[rows["type"] == "Car"]
        car_boxes = cars[["x1", "y1", "x2", "y2"]].to_numpy(float)
        car_occ = cars["occlusion"].to_numpy(int)
        car_trunc = cars["truncation"].to_numpy(float)
        car_gid = cars["object_idx"].to_numpy(int)
        ign = rows[rows["type"].isin(ignore_types)]
        ignore_boxes = ign[["x1", "y1", "x2", "y2"]].to_numpy(float)

        p = preds[fid]
        cb_all, cc_all = p["car_boxes"].astype(float), p["car_conf"].astype(float)
        op = cc_all >= conf
        cb_op, cc_op = cb_all[op], cc_all[op]
        veh_mask = p["veh_conf"] >= conf
        veh_boxes = p["veh_boxes"][veh_mask].astype(float)
        veh_conf = p["veh_conf"][veh_mask].astype(float)
        cand_boxes, cand_conf = p["cand_boxes"].astype(float), p["cand_conf"].astype(float)

        n_gt += len(car_boxes)

        # floor matching -> AP arrays
        mf = match_one_to_one(cb_all, cc_all, car_boxes, ignore_boxes, iou_thr, ign_iou)
        keep = mf["pred_label"] != "ignore"
        scores_floor.extend(cc_all[keep].tolist())
        tp_floor.extend((mf["pred_label"][keep] == "tp").astype(float).tolist())

        # operating-point matching -> detection flags, FP, merge info
        mo = match_one_to_one(cb_op, cc_op, car_boxes, ignore_boxes, iou_thr, ign_iou)
        detected = mo["gt_match_pred"] >= 0
        TP_op += int(detected.sum())
        FP_op += int((mo["pred_label"] == "fp").sum())

        # per-level AP input
        per_image_level.append({
            "car_boxes": car_boxes, "car_occ": car_occ,
            "ignore_boxes": ignore_boxes, "pred_boxes": cb_all, "pred_scores": cc_all})

        # pairwise overlap input
        if len(car_boxes) >= 2:
            pm = pairwise_iou(car_boxes)
            max_overlap = np.array([np.max(np.delete(pm[i], i)) if len(car_boxes) > 1 else 0.0
                                    for i in range(len(car_boxes))])
            pair_records.extend(analyze_image_pairs(car_boxes, mo["gt_match_pred"], cb_op))
        else:
            max_overlap = np.zeros(len(car_boxes))

        # failure classification for missed cars
        missed = [int(i) for i in np.where(~detected)[0]]
        fails = classify_missed_cars(
            car_boxes, missed, mo["pred_match_gt"], cb_op, cc_op,
            veh_boxes, veh_conf, cand_boxes, cand_conf, conf, iou_thr, loc_low) if missed else {}

        # per-object records
        for i in range(len(car_boxes)):
            det = bool(detected[i])
            pj = mo["gt_match_pred"][i]
            rec = {
                "image_id": fid, "gt_id": int(car_gid[i]), "occlusion": int(car_occ[i]),
                "truncation": float(car_trunc[i]),
                "bbox_w": float(car_boxes[i, 2] - car_boxes[i, 0]),
                "bbox_h": float(car_boxes[i, 3] - car_boxes[i, 1]),
                "bbox_area": float((car_boxes[i, 2] - car_boxes[i, 0]) * (car_boxes[i, 3] - car_boxes[i, 1])),
                "max_overlap_iou": float(max_overlap[i]),
                "detected": det,
                "confidence": float(cc_op[pj]) if det else np.nan,
                "matched_iou": float(mo["gt_match_iou"][i]) if det else np.nan,
                "failure_type": fails[i]["type"] if i in fails else ("" if det else "detection_candidate"),
            }
            per_obj.append(rec)
            if not det and i in fails:
                fail_counter[fails[i]["type"]] += 1

        # cache for qualitative viz
        viz_cache[fid] = {
            "car_boxes": car_boxes, "car_occ": car_occ, "car_gid": car_gid,
            "detected": detected, "fails": {k: v["type"] for k, v in fails.items()},
            "op_boxes": cb_op, "op_conf": cc_op, "op_label": mo["pred_label"],
        }

    # ---------- overall metrics ----------
    scores_floor = np.array(scores_floor); tp_floor = np.array(tp_floor)
    prec, rec, ap50 = pr_curve_and_ap(scores_floor, tp_floor, n_gt)
    ap_by_iou = {}
    for t in np.round(np.arange(ev["ap_iou_start"], ev["ap_iou_end"] + 1e-9, ev["ap_iou_step"]), 2):
        s, tpf, ng = [], [], 0
        for im in per_image_level:
            ng += len(im["car_boxes"])
            m = match_one_to_one(im["pred_boxes"], im["pred_scores"], im["car_boxes"],
                                 im["ignore_boxes"], float(t), ign_iou)
            k = m["pred_label"] != "ignore"
            s.extend(np.asarray(im["pred_scores"])[k].tolist())
            tpf.extend((m["pred_label"][k] == "tp").astype(float).tolist())
        ap_by_iou[float(t)] = pr_curve_and_ap(s, tpf, ng)[2]
    map5095 = float(np.mean(list(ap_by_iou.values())))
    ap75 = ap_by_iou.get(0.75, float("nan"))

    FN_op = n_gt - TP_op
    precision = TP_op / (TP_op + FP_op) if (TP_op + FP_op) else 0.0
    recall = TP_op / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    overall = {
        "conf_threshold": conf, "nms_iou": bcfg["inference"]["nms_iou_threshold"],
        "tp_iou_threshold": iou_thr, "n_gt_car": n_gt,
        "TP": TP_op, "FP": FP_op, "FN": FN_op,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "miss_rate": round(1 - recall, 4),
        "AP50": round(ap50, 4), "AP75": round(ap75, 4), "mAP50_95": round(map5095, 4),
    }
    pd.DataFrame([overall]).to_csv(out / "overall_metrics.csv", index=False)
    print("[eval] overall:", overall)

    # conf vs F1 sweep (floor tp flags)
    confs = np.round(np.arange(0.05, 0.96, 0.05), 2)
    sweep = [prf_at_threshold(scores_floor, tp_floor, n_gt, c) for c in confs]
    f1s = [s["f1"] for s in sweep]
    best_conf = None if args.split == "test" else float(confs[int(np.argmax(f1s))])
    pd.DataFrame(sweep).to_csv(out / "conf_f1_sweep.csv", index=False)

    # ---------- occlusion ----------
    obj_df = pd.DataFrame(per_obj)
    car_df = obj_df.rename(columns={"confidence": "matched_score"})
    car_df["matched_score"] = car_df["matched_score"].fillna(0.0)
    car_df["matched_iou"] = car_df["matched_iou"].fillna(0.0)
    occ_stats = group_recall_stats(car_df[["occlusion", "detected", "matched_iou", "matched_score"]])
    level_ap = [per_level_ap(per_image_level, lv, iou_thr, ign_iou) for lv in (0, 1, 2)]
    ap_map = {r["level"]: r["ap50"] for r in level_ap}
    occ_stats["ap50"] = occ_stats["group"].map({
        "Non-Occluded (L0)": ap_map.get(0), "Partially Occluded (L1)": ap_map.get(1),
        "Largely Occluded (L2)": ap_map.get(2), "All Occluded (L1+L2)": np.nan})
    occ_stats.to_csv(out / "occlusion_metrics.csv", index=False)
    print("[eval] occlusion:\n", occ_stats.to_string(index=False))

    # ---------- overlap ----------
    pr_df = pd.DataFrame(pair_records)
    order = ["IoU=0", "0<IoU<0.1", "0.1<=IoU<0.3", "0.3<=IoU<0.5", "IoU>=0.5"]
    ov_rows = []
    for b in order:
        sub = pr_df[pr_df["bin"] == b] if len(pr_df) else pd.DataFrame()
        n = len(sub)
        both = int((sub["outcome"] == "both").sum()) if n else 0
        one = int((sub["outcome"] == "one").sum()) if n else 0
        none = int((sub["outcome"] == "none").sum()) if n else 0
        merge = int(sub["merge_suspect"].sum()) if n else 0
        ov_rows.append({"iou_bin": b, "pairs": n, "both_detected": both,
                        "one_detected": one, "none_detected": none,
                        "overlap_pair_recall": round(both / n, 4) if n else np.nan,
                        "pair_miss_rate": round((one + none) / n, 4) if n else np.nan,
                        "shared_box_pairs": merge})
    ov_df = pd.DataFrame(ov_rows)
    ov_df.to_csv(out / "overlap_metrics.csv", index=False)
    print("[eval] overlap:\n", ov_df.to_string(index=False))

    # ---------- failure ----------
    total_missed = int((~obj_df["detected"]).sum())
    fa_rows = [{"failure_type": t, "count": fail_counter[t],
                "ratio_of_missed": round(fail_counter[t] / total_missed, 4) if total_missed else 0.0}
               for t in FAILURE_TYPES]
    # by occlusion
    for lv in (0, 1, 2):
        sub = obj_df[(obj_df["occlusion"] == lv) & (~obj_df["detected"])]
        vc = sub["failure_type"].value_counts()
        for t in FAILURE_TYPES:
            fa_rows.append({"failure_type": f"L{lv}:{t}", "count": int(vc.get(t, 0)),
                            "ratio_of_missed": round(int(vc.get(t, 0)) / max(1, len(sub)), 4)})
    pd.DataFrame(fa_rows).to_csv(out / "failure_analysis.csv", index=False)
    obj_df.to_csv(out / "per_object_results.csv", index=False)
    print("[eval] failure (overall missed=%d):" % total_missed,
          {t: fail_counter[t] for t in FAILURE_TYPES})

    # ---------- figures ----------
    plots.pr_curve(rec, prec, ap50, out / "fig_pr_curve")
    plots.conf_vs_f1(confs, f1s, out / "fig_conf_vs_f1", best=best_conf)
    g = occ_stats
    plots.group_bar(g["group"], g["recall"], "Occlusion Level vs Recall", "Recall", out / "fig_occ_vs_recall")
    plots.group_bar(g["group"], g["miss_rate"], "Occlusion Level vs Miss Rate", "Miss Rate", out / "fig_occ_vs_missrate")
    plots.group_bar(g["group"], g["avg_detection_confidence"], "Occlusion Level vs Detection Confidence",
                    "Avg Detection Confidence", out / "fig_occ_vs_confidence")
    plots.overlap_pair_recall(ov_df["iou_bin"], ov_df["pairs"], ov_df["overlap_pair_recall"].fillna(0),
                              out / "fig_overlap_pair_recall")
    plots.failure_type_distribution({t: fail_counter[t] for t in FAILURE_TYPES}, out / "fig_failure_types")

    # ---------- qualitative viz ----------
    render_qualitative(viz_cache, img_dir, out / "qualitative", args.viz, conf)

    # ---------- report ----------
    write_report(out, overall, occ_stats, ov_df, fail_counter, total_missed,
                 best_conf, ap_by_iou, dcfg, bcfg, len(ids), n_gt)
    print(f"[eval] DONE -> {out}")


def _items(fid, vc, conf):
    gt_items, pred_items = [], []
    for i in range(len(vc["car_boxes"])):
        gt_items.append({"box": vc["car_boxes"][i], "status": "tp" if vc["detected"][i] else "fn",
                         "occ": int(vc["car_occ"][i]), "gid": int(vc["car_gid"][i])})
    for j in range(len(vc["op_boxes"])):
        lab = vc["op_label"][j]
        status = "tp" if lab == "tp" else ("fp" if lab == "fp" else None)
        if status:
            pred_items.append({"box": vc["op_boxes"][j], "status": status,
                               "conf": float(vc["op_conf"][j]), "pid": j})
    return gt_items, pred_items


def render_qualitative(viz_cache, img_dir, out, k, conf):
    out.mkdir(parents=True, exist_ok=True)
    picked = {}
    def take(name, pred):
        hits = [fid for fid in viz_cache if pred(viz_cache[fid])][:k]
        picked[name] = hits
    take("normal_tp", lambda v: any(v["detected"][i] and v["car_occ"][i] == 0 for i in range(len(v["car_boxes"]))))
    take("partial_occ_success", lambda v: any(v["detected"][i] and v["car_occ"][i] == 1 for i in range(len(v["car_boxes"]))))
    take("partial_occ_fail", lambda v: any((not v["detected"][i]) and v["car_occ"][i] == 1 for i in range(len(v["car_boxes"]))))
    take("large_occ_fail", lambda v: any((not v["detected"][i]) and v["car_occ"][i] == 2 for i in range(len(v["car_boxes"]))))
    take("nms_suppression", lambda v: any(t == "nms_suppression" for t in v["fails"].values()))
    take("false_positive", lambda v: any(l == "fp" for l in v["op_label"]))
    # one-of-pair detected: two overlapping cars, exactly one detected
    def pair_one(v):
        cb = v["car_boxes"]
        if len(cb) < 2:
            return False
        pm = pairwise_iou(cb)
        for i in range(len(cb)):
            for j in range(i + 1, len(cb)):
                if pm[i, j] > 0.1 and (v["detected"][i] != v["detected"][j]):
                    return True
        return False
    take("overlap_one_detected", pair_one)
    manifest = []
    for name, fids in picked.items():
        for fid in fids:
            im0 = cv2.imread(str(img_dir / f"{fid}.png"))
            if im0 is None:
                continue
            gi, pi = _items(fid, viz_cache[fid], conf)
            visualize(im0, gi, pi, out / f"{name}__{fid}.jpg", title=f"{name} | {LEGEND}")
            manifest.append({"category": name, "image_id": fid})
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    print(f"[viz] rendered {len(manifest)} qualitative images -> {out}")


def write_report(out, overall, occ, ov, fail, missed, best_conf, ap_by_iou, dcfg, bcfg, n_frames, n_gt):
    L = []
    L.append(f"# {bcfg['experiment']['name']} KITTI evaluation\n")
    L.append(f"Car class {bcfg['coco_mapping']['car_class_id']}. Van and DontCare are neutral.\n")
    L.append(f"- Test frames: {n_frames} | GT cars: {n_gt} | conf={overall['conf_threshold']} | "
             f"NMS IoU={overall['nms_iou']} | match IoU={overall['tp_iou_threshold']}\n")
    L.append("## 1. Overall detection performance\n")
    L.append("| P | R | F1 | AP50 | AP75 | mAP50-95 | TP | FP | FN | MissRate |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    L.append(f"| {overall['precision']} | {overall['recall']} | {overall['f1']} | {overall['AP50']} | "
             f"{overall['AP75']} | {overall['mAP50_95']} | {overall['TP']} | {overall['FP']} | "
             f"{overall['FN']} | {overall['miss_rate']} |\n")
    if best_conf is not None:
        L.append(f"Best-F1 confidence (sweep) = {best_conf}\n")
    L.append("## 2. Occlusion-level performance\n")
    L.append(occ.to_markdown(index=False))
    L.append("\n## 3. Vehicle-overlap pair recall\n")
    L.append(ov.to_markdown(index=False))
    L.append("\n## 4. Failure-type distribution (missed cars)\n")
    L.append(f"Total missed cars = {missed}\n")
    L.append("| failure_type | count | ratio |")
    L.append("|---|---|---|")
    for t in FAILURE_TYPES:
        L.append(f"| {t} | {fail[t]} | {round(fail[t]/missed,4) if missed else 0} |")
    L.append("\n## 5. AP by IoU threshold\n")
    L.append("| IoU | AP |\n|---|---|")
    for t, a in ap_by_iou.items():
        L.append(f"| {t} | {round(a,4)} |")
    (out / "baseline_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
