#!/usr/bin/env python
"""Experiment B (Issue #10) — YOLO11n KITTI fine-tuning entrypoint (config-driven).

Modes:
  (default)      dry-run: validate config/splits and print a resource/time estimate (no training)
  --calibrate    1-epoch calibration in a SEPARATE dir (project/calibrate) to measure epoch time/VRAM
  --run          full fine-tuning (epochs from configs/train.yaml)
  --resume PATH  resume a full run from last.pt

Calibration and full runs BOTH start from the ORIGINAL pretrained weight (configs/train.yaml:model),
never from a calibration checkpoint. Shares the same split + eval as Experiment A.
"""
import argparse
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--resume", default=None, help="path to last.pt to resume a full run")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.train_config))
    n_train = len((ROOT / "data/splits/train_ids.txt").read_text().split())
    n_val = len((ROOT / "data/splits/val_ids.txt").read_text().split())
    device = args.device if args.device is not None else cfg.get("device", 0)
    iters = -(-n_train // cfg["batch"])

    print(f"[train] train={n_train} val={n_val} batch={cfg['batch']} -> {iters} iters/epoch | device={device}")

    if not (args.calibrate or args.run or args.resume):
        print("\n=== DRY RUN (no training) ===")
        print(f"  epochs={cfg['epochs']} -> {iters * cfg['epochs']} total iters")
        print("  Measure real epoch time with:  python scripts/train_baseline.py --calibrate")
        print("  Est. total time ≈ (calibration epoch seconds) x epochs. See docs/RUNPOD.md for cost.")
        return

    from ultralytics import YOLO
    if args.resume:
        weights, name, epochs, patience, resume = args.resume, "full", cfg["epochs"], cfg["patience"], True
    elif args.calibrate:
        weights, name, epochs, patience, resume = cfg["model"], "calibrate", 1, 0, False
    else:
        weights, name, epochs, patience, resume = cfg["model"], "full", cfg["epochs"], cfg["patience"], False

    print(f"[train] mode={name} weights={weights} epochs={epochs} resume={resume}")
    model = YOLO(weights)
    from trace_assignment import attach
    attach(model, ROOT / cfg["project"] / name / "assignment.csv")
    model.train(
        data=str(ROOT / cfg["data"]), epochs=epochs, batch=cfg["batch"], imgsz=cfg["imgsz"],
        optimizer=cfg["optimizer"], lr0=cfg["lr0"], lrf=cfg.get("lrf", 0.01),
        momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],
        warmup_epochs=cfg.get("warmup_epochs", 3.0), amp=cfg["amp"],
        patience=patience, seed=cfg["seed"], save_period=cfg["save_period"],
        device=device, workers=cfg.get("workers", 8),
        project=str(ROOT / cfg["project"]), name=name, resume=resume, exist_ok=True,
    )
    print(f"[train] done. weights at {ROOT / cfg['project'] / name / 'weights'} (best.pt / last.pt)")


if __name__ == "__main__":
    main()
