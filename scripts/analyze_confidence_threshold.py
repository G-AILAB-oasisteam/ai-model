#!/usr/bin/env python
"""Issue #14 — Confidence-threshold analysis.

Best operating threshold is selected on the VALIDATION split (model-selection), while the
TEST-split curve is reported strictly as EXPLORATORY (never used to pick the threshold).
Also reports per-occlusion-level Recall vs threshold. Reuses cached predictions.
"""
import argparse, pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.matching import match_one_to_one
from src.evaluation.metrics import prf_at_threshold


def process_split(preds, meta, ids, ignore_types, iou_thr, ign_iou):
    scores, tp = [], []
    gt_occ, gt_score = [], []
    for fid in ids:
        mi = meta[meta["image_id"] == fid]
        cars = mi[mi["type"] == "Car"]
        cb = cars[["x1", "y1", "x2", "y2"]].to_numpy(float); occ = cars["occlusion"].to_numpy(int)
        ign = mi[mi["type"].isin(ignore_types)][["x1", "y1", "x2", "y2"]].to_numpy(float)
        p = preds[fid]
        r = match_one_to_one(p["car_boxes"], p["car_conf"], cb, ign, iou_thr, ign_iou)
        keep = r["pred_label"] != "ignore"
        scores.extend(np.asarray(p["car_conf"])[keep].tolist())
        tp.extend((r["pred_label"][keep] == "tp").astype(float).tolist())
        gm = r["gt_match_pred"]
        for i in range(len(cb)):
            gt_occ.append(int(occ[i]))
            gt_score.append(float(p["car_conf"][gm[i]]) if gm[i] >= 0 else -1.0)
    return (np.array(scores), np.array(tp), len(gt_occ),
            np.array(gt_occ), np.array(gt_score))


def sweep(scores, tp, n_gt, grid):
    return pd.DataFrame([prf_at_threshold(scores, tp, n_gt, c) for c in grid])


def occ_recall_vs_thr(gt_occ, gt_score, grid, levels=(0, 1, 2)):
    rows = []
    for t in grid:
        row = {"conf": round(float(t), 2)}
        for lv in levels:
            mask = gt_occ == lv; n = int(mask.sum())
            det = int(((gt_score >= t) & mask).sum())
            row[f"recall_L{lv}"] = round(det / n, 4) if n else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    dcfg = yaml.safe_load(open(ROOT / "configs/dataset.yaml"))
    bcfg = yaml.safe_load(open(ROOT / "configs/baseline.yaml"))
    out = ROOT / bcfg["experiment"]["out_dir"]
    iou_thr = bcfg["evaluation"]["tp_iou_threshold"]; ign_iou = bcfg["evaluation"]["ignore_iou_threshold"]
    ignore_types = set(dcfg["class_policy"]["ignore_classes"])
    meta = pd.read_csv(ROOT / dcfg["paths"]["metadata_csv"], dtype={"image_id": str})
    meta["image_id"] = meta["image_id"].str.zfill(6)
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)

    data = {}
    for split in ("val", "test"):
        pkl = out / f"predictions_{split}.pkl"
        if not pkl.exists():
            print(f"[thr] WARNING: {pkl.name} missing — skipping {split}"); continue
        ids = (ROOT / dcfg["paths"]["splits_dir"] / f"{split}_ids.txt").read_text().split()
        preds = pickle.load(open(pkl, "rb")); ids = [i for i in ids if i in preds]
        s, tp, n_gt, go, gs = process_split(preds, meta, ids, ignore_types, iou_thr, ign_iou)
        prf = sweep(s, tp, n_gt, grid); prf.insert(0, "split", split)
        occ = occ_recall_vs_thr(go, gs, grid); occ.insert(0, "split", split)
        data[split] = (prf, occ, n_gt)

    allprf = pd.concat([v[0] for v in data.values()], ignore_index=True)
    allocc = pd.concat([v[1] for v in data.values()], ignore_index=True)
    allprf.to_csv(out / "threshold_prf_by_split.csv", index=False)
    allocc.to_csv(out / "threshold_occlusion_recall_by_split.csv", index=False)

    # VAL-based selection (model selection); TEST is exploratory only
    best_conf = None
    if "val" in data:
        vprf = data["val"][0]; best_conf = float(vprf.loc[vprf["f1"].idxmax(), "conf"])
        with open(out / "selected_threshold.yaml", "w") as f:
            yaml.safe_dump({"selection_split": "val",
                            "best_f1_threshold": best_conf,
                            "val_best_f1": float(vprf["f1"].max()),
                            "note": "Chosen on validation split. Test curve is exploratory only."}, f)
        print(f"[thr] VAL-selected best-F1 threshold = {best_conf} (val F1={vprf['f1'].max():.4f})")

    # plot F1 vs conf (val solid, test dashed+exploratory)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    for split, style in (("val", "-o"), ("test", "--s")):
        if split in data:
            d = data[split][0]
            ax.plot(d["conf"], d["f1"], style, ms=3,
                    label=f"{split}" + (" (selection)" if split == "val" else " (exploratory)"))
    if best_conf is not None:
        ax.axvline(best_conf, color="r", ls=":", label=f"val best={best_conf:.2f}")
    ax.set_xlabel("Confidence Threshold"); ax.set_ylabel("F1-score")
    ax.set_title("Confidence Threshold vs F1 (val=selection, test=exploratory)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out / "fig_threshold_f1_val_test.png", bbox_inches="tight")
    fig.savefig(out / "fig_threshold_f1_val_test.pdf", bbox_inches="tight"); plt.close(fig)

    # occlusion recall vs threshold (val)
    if "val" in data:
        occ = data["val"][1]
        fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
        for lv in (0, 1, 2):
            ax.plot(occ["conf"], occ[f"recall_L{lv}"], "-o", ms=3, label=f"L{lv}")
        ax.set_xlabel("Confidence Threshold"); ax.set_ylabel("Recall (val)")
        ax.set_title("Occlusion-level Recall vs Confidence Threshold (val)")
        ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(out / "fig_threshold_occ_recall_val.png", bbox_inches="tight")
        fig.savefig(out / "fig_threshold_occ_recall_val.pdf", bbox_inches="tight"); plt.close(fig)

    print(allprf.to_string(index=False))


if __name__ == "__main__":
    main()
