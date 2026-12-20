"""Paired image bootstrap for differences in micro recall on fixed test predictions."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.size_occlusion import HEIGHT_BINS, height_bin


def read_objects(directory):
    df = pd.read_csv(ROOT / directory / "per_object_results.csv", dtype={"image_id": str})
    if df.detected.dtype != bool:
        raise ValueError("Expected complete boolean detection flags")
    indexed = df.set_index(["image_id", "gt_id"]).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("Duplicate object ID")
    return indexed


def summarize(a, b, ids, reps, seed):
    cols = ["occlusion", "truncation", "bbox_w", "bbox_h"]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
    index = pd.Index(ids)
    ix = index.get_indexer(a.index.get_level_values("image_id"))
    if ix.min() < 0:
        raise ValueError("Object outside test split")
    occ = a.occlusion
    bins = a.bbox_h.map(height_bin)
    groups = {"Overall": np.ones(len(a), bool), "L1+L2": occ.isin([1, 2])}
    groups.update({f"L{k}": occ == k for k in range(3)})
    for k in range(3):
        groups[f"Untruncated L{k}"] = (occ == k) & (a.truncation == 0)
    for _, _, name in HEIGHT_BINS:
        for k in range(3):
            groups[f"{name} L{k}"] = (bins == name) & (occ == k)
    counts = []
    for mask in groups.values():
        counts.extend(np.bincount(ix[mask], weights=value[mask], minlength=len(ids))
                      for value in (np.ones(len(a)), a.detected.to_numpy(), b.detected.to_numpy()))
    matrix = np.stack(counts, axis=1)
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0, reps, 256):
        draws = rng.integers(len(ids), size=(min(256, reps-i), len(ids)))
        weights = np.stack([np.bincount(row, minlength=len(ids)) for row in draws])
        samples.append((weights @ matrix).reshape(len(draws), -1, 3))
    boot = np.concatenate(samples)
    rows = []
    for j, group in enumerate(groups):
        n, x, y = matrix[:, 3*j:3*j+3].sum(axis=0)
        valid = boot[:, j, 0] > 0
        row = dict(group=group, gt=int(n), images=int((matrix[:, 3*j] > 0).sum()),
                   valid_reps=int(valid.sum()))
        if n and valid.any():
            total, aa, bb = boot[valid, j].T
            for name, point, values in (("A", x, aa), ("B", y, bb), ("delta", y-x, bb-aa)):
                row[name] = point / n
                row[name+"_lo"], row[name+"_hi"] = np.quantile(values / total, [.025, .975])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-a", default="experiments/yolo11n_baseline")
    parser.add_argument("--exp-b", default="experiments/yolo11n_finetune/eval")
    parser.add_argument("--out", default="experiments/comparison")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ids = (ROOT / "data/splits/test_ids.txt").read_text().split()
    a, b = read_objects(args.exp_a), read_objects(args.exp_b)
    df = summarize(a, b, ids, args.reps, args.seed)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    rows = []
    for label, data in [("A", a), ("B", b)]:
        hits = data[data.detected]
        for ax, key in zip(axes, ["confidence", "matched_iou"]):
            values = np.sort(hits[key].to_numpy())
            ax.step(values, np.arange(1, len(values)+1)/len(values), label=label)
            ax.set(xlabel=key, ylabel="Cumulative fraction of TP", xlim=(0, 1), ylim=(0, 1))
            ax.legend()
            for level, group in hits.groupby("occlusion"):
                q = group[key].quantile([.1,.5,.9]).values
                rows.append([label, key, level, len(group), *q])
    pd.DataFrame(rows, columns=["model","metric","level","n","p10","median","p90"]).to_csv(
        out / "tp_distribution.csv", index=False)
    fig.savefig(out/"tp_distribution.png", dpi=300)
    plt.close(fig)
    df.to_csv(out / "paired_recall.csv", index=False)
    note = f"""# Test recall and paired differences

We resampled {len(ids)} test images with replacement {args.reps} times (seed {args.seed}).
Each draw retained all cars and both models' outcomes together. Recall is total hits divided
by total ground truths. Delta is B minus A. Limits are pointwise 95% percentile intervals.
Empty draws are excluded within each group. Overall includes unknown occlusion when present.
Height bins include the lower bound and exclude the upper bound.
Subgroups are exploratory without multiplicity correction. Sparse groups can give unstable
intervals. Image resampling assumes independent frames and omits training seed variation.
The intervals describe fixed models and do not establish causal effects of occlusion.

"""
    (out / "paired_recall.md").write_text(note + df.to_markdown(index=False, floatfmt=".4f"))
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    y = np.arange(len(df))
    ax.axvline(0, color="0.6", lw=1)
    ax.hlines(y, 100*df.delta_lo, 100*df.delta_hi, color="#15667e")
    ax.scatter(100*df.delta, y, color="#15667e", s=22)
    ax.set_yticks(y, df.group + " (n=" + df["gt"].astype(str) + ")")
    ax.invert_yaxis()
    ax.set_xlabel("Recall difference B − A (percentage points), 95% bootstrap CI")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"paired_recall.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
