#!/usr/bin/env python
"""Issue #13 driver: Size x Occlusion metrics + heatmap figures (reuses cached predictions)."""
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
from src.analysis.size_occlusion import compute, HEIGHT_BINS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); a = ap.parse_args()
    dcfg = yaml.safe_load(open(ROOT / "configs/dataset.yaml"))
    bcfg = yaml.safe_load(open(ROOT / "configs/baseline.yaml"))
    out = ROOT / bcfg["experiment"]["out_dir"]
    meta = pd.read_csv(ROOT / dcfg["paths"]["metadata_csv"], dtype={"image_id": str})
    meta["image_id"] = meta["image_id"].str.zfill(6)
    ids = (ROOT / dcfg["paths"]["splits_dir"] / f"{a.split}_ids.txt").read_text().split()
    preds = pickle.load(open(out / f"predictions_{a.split}.pkl", "rb"))
    ids = [i for i in ids if i in preds]
    df, _ = compute(preds, meta, ids, set(dcfg["class_policy"]["ignore_classes"]),
                    bcfg["inference"]["conf_threshold"], bcfg["evaluation"]["tp_iou_threshold"],
                    bcfg["evaluation"]["ignore_iou_threshold"])
    df.to_csv(out / "size_occlusion_metrics.csv", index=False)
    print(df.to_string(index=False))

    order = [b[2] for b in HEIGHT_BINS]
    for metric in ("recall", "ap50"):
        piv = df.pivot(index="height_bin", columns="occlusion", values=metric).reindex(order)
        fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
        im = ax.imshow(piv.values.astype(float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"L{c}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                        color="w" if (np.isnan(v) or v < 0.6) else "k", fontsize=9)
        ax.set_title(f"Size x Occlusion — {metric.upper()}")
        ax.set_xlabel("Occlusion Level"); ax.set_ylabel("BBox Height")
        fig.colorbar(im, ax=ax, shrink=0.8); fig.tight_layout()
        fig.savefig(out / f"fig_size_occlusion_{metric}.png", bbox_inches="tight")
        fig.savefig(out / f"fig_size_occlusion_{metric}.pdf", bbox_inches="tight")
        plt.close(fig)
    print(f"[size_occ] wrote size_occlusion_metrics.csv + heatmaps -> {out}")


if __name__ == "__main__":
    main()
