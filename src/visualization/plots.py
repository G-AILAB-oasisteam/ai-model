"""Publication figures (Section 8). Every figure saved as PNG + PDF at 300 DPI.
Titles and axis labels are in English."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DPI = 300
plt.rcParams.update({"figure.dpi": DPI, "savefig.dpi": DPI, "font.size": 11})


def _save(fig, out_stem):
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{out_stem}.png", bbox_inches="tight")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def occlusion_distribution(level_counts: dict, out_stem, labels=None):
    labels = labels or {0: "L0 Visible", 1: "L1 Partial", 2: "L2 Large", 3: "L3 Unknown"}
    keys = sorted(level_counts)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([labels.get(k, str(k)) for k in keys], [level_counts[k] for k in keys],
                  color=["#2c7fb8", "#7fcdbb", "#fdae61", "#d7191c"][:len(keys)])
    ax.bar_label(bars)
    ax.set_title("KITTI Car Occlusion Level Distribution")
    ax.set_xlabel("Occlusion Level"); ax.set_ylabel("Number of Cars")
    _save(fig, out_stem)


def group_bar(groups, values, title, ylabel, out_stem, fmt="{:.3f}"):
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(groups, values, color="#2c7fb8")
    ax.bar_label(bars, fmt=fmt)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("Occlusion Group")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    _save(fig, out_stem)


def bbox_iou_distribution(ious, out_stem):
    fig, ax = plt.subplots(figsize=(6, 4))
    ious = np.asarray(ious, float)
    ax.hist(ious[ious > 0], bins=30, color="#7fcdbb", edgecolor="k", linewidth=0.3)
    ax.set_title("GT Car-Car Pairwise Bounding Box IoU Distribution (IoU>0)")
    ax.set_xlabel("Pairwise IoU"); ax.set_ylabel("Number of Car Pairs")
    _save(fig, out_stem)


def overlap_pair_recall(bin_labels, pair_counts, recalls, out_stem):
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(bin_labels, recalls, color="#fdae61")
    ax.bar_label(bars, fmt="{:.3f}")
    ax.set_ylim(0, 1.05)
    ax.set_title("Vehicle Overlap IoU vs Pair Recall")
    ax.set_xlabel("GT Car-Car IoU bin"); ax.set_ylabel("Overlap Pair Recall")
    for i, c in enumerate(pair_counts):
        ax.text(i, 0.02, f"n={c}", ha="center", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    _save(fig, out_stem)


def failure_type_distribution(type_counts: dict, out_stem):
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = list(type_counts)
    bars = ax.bar(keys, [type_counts[k] for k in keys], color="#d7191c")
    ax.bar_label(bars)
    ax.set_title("Baseline Failure Type Distribution (Missed Cars)")
    ax.set_xlabel("Failure Type"); ax.set_ylabel("Count")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, out_stem)


def pr_curve(recall, precision, ap, out_stem):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, "-", color="#2c7fb8", lw=2, label=f"AP@0.5={ap:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall Curve (Car, IoU=0.5)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(); ax.grid(alpha=0.3)
    _save(fig, out_stem)


def conf_vs_f1(confs, f1s, out_stem, best=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(confs, f1s, "-o", ms=3, color="#2c7fb8")
    if best is not None:
        ax.axvline(best, color="#d7191c", ls="--", label=f"best conf={best:.2f}")
        ax.legend()
    ax.set_title("Confidence Threshold vs F1-score (Car)")
    ax.set_xlabel("Confidence Threshold"); ax.set_ylabel("F1-score"); ax.grid(alpha=0.3)
    _save(fig, out_stem)
