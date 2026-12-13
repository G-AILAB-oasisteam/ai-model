#!/usr/bin/env python
"""Step 13 (Experiment B): fine-tuning entrypoint + compute/time estimate.

By default this performs a DRY RUN: it validates the Ultralytics data config, checks the
splits, and prints an estimated resource/time budget. Pass --run to actually fine-tune.
Both experiments share the same test split + evaluation (evaluate_baseline.py)."""
import argparse
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/kitti_yolo.yaml")
    ap.add_argument("--baseline-config", default="configs/baseline.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--run", action="store_true", help="actually train (otherwise dry-run estimate)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    bcfg = yaml.safe_load(open(root / args.baseline_config))
    data = yaml.safe_load(open(root / args.data))
    device = args.device or bcfg["inference"]["device"]
    n_train = len((root / "data/splits/train_ids.txt").read_text().split())
    n_val = len((root / "data/splits/val_ids.txt").read_text().split())

    print(f"[train] data={args.data} train={n_train} val={n_val} device={device}")
    print(f"[train] weights={bcfg['model']['weights']} imgsz={bcfg['model']['imgsz']}")
    if not args.run:
        iters_per_epoch = -(-n_train // args.batch)  # ceil
        print("\n=== DRY RUN — fine-tuning NOT executed ===")
        print(f"  epochs={args.epochs} batch={args.batch} -> {iters_per_epoch} iters/epoch, "
              f"{iters_per_epoch*args.epochs} total iters")
        print("  Run with --run to execute. See baseline_report.md for the measured per-iter"
              " estimate and projected wall-clock on this machine.")
        return

    from ultralytics import YOLO
    model = YOLO(bcfg["model"]["weights"])
    model.train(data=str(root / args.data), epochs=args.epochs, batch=args.batch,
                imgsz=bcfg["model"]["imgsz"], device=device,
                project=str(root / bcfg["experiment"]["out_dir"] / "runs"),
                name="finetune", seed=bcfg_seed(bcfg))


def bcfg_seed(bcfg):
    return 42


if __name__ == "__main__":
    main()
