#!/usr/bin/env python
"""Issue #16 driver — build A/B comparison CSVs + Markdown (+ grouped bars if B exists)."""
import argparse
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.compare_experiments import compare_overall, compare_occlusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-a", default="experiments/yolo11n_baseline")
    ap.add_argument("--exp-b", default="experiments/yolo11n_finetune/eval")
    ap.add_argument("--out", default="experiments/comparison")
    args = ap.parse_args()
    a_dir, b_dir, out = ROOT / args.exp_a, ROOT / args.exp_b, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    overall, b_present = compare_overall(a_dir, b_dir)
    occ = compare_occlusion(a_dir, b_dir)
    overall.to_csv(out / "comparison_overall.csv", index=False)
    if occ is not None:
        occ.to_csv(out / "comparison_occlusion.csv", index=False)

    L = ["# Experiment A vs B — Comparison\n"]
    if not b_present:
        L.append("> **Experiment B has NOT been run yet.** B columns are `not_run`; no numbers are "
                 "fabricated. Re-run this script after RunPod fine-tuning + evaluation completes.\n")
    L.append(f"- A = `{args.exp_a}` | B = `{args.exp_b}` (same Test split + evaluation code)\n")
    L.append("## Overall metrics\n"); L.append(overall.to_markdown(index=False))
    if occ is not None:
        L.append("\n## Occlusion-level (Recall / Miss / AP50)\n"); L.append(occ.to_markdown(index=False))
    if not b_present:
        L.append("\n## Metrics pending Experiment B (same procedure as A)\n")
        L.append("- Size x Occlusion, GT Pair-IoU Recall, Confidence distribution, failure-type distribution, "
             "inference latency/FPS. Efficiency must be compared on IDENTICAL hardware/precision/batch.\n")
    (out / "comparison_report.md").write_text("\n".join(L))

    if b_present:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        m = overall[overall.metric.isin(["precision", "recall", "f1", "AP50", "AP75", "mAP50_95"])]
        x = range(len(m)); w = 0.38
        fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
        ax.bar([i - w / 2 for i in x], m.experiment_A.astype(float), w, label="A (COCO-pretrained)")
        ax.bar([i + w / 2 for i in x], m.experiment_B.astype(float), w, label="B (fine-tuned)")
        ax.set_xticks(list(x)); ax.set_xticklabels(m.metric, rotation=15)
        ax.set_title("Experiment A vs B — Overall"); ax.legend(); fig.tight_layout()
        fig.savefig(out / "fig_compare_overall.png", bbox_inches="tight")
        fig.savefig(out / "fig_compare_overall.pdf", bbox_inches="tight"); plt.close(fig)

    print(overall.to_string(index=False))
    print(f"\n[compare] B present: {b_present} -> {out}")


if __name__ == "__main__":
    main()
