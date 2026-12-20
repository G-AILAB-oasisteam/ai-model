#!/usr/bin/env python
"""Step 6-8 (Experiment A): COCO-pretrained YOLO11n inference on a KITTI split + efficiency benchmark.

Writes experiments/<name>/predictions_<split>.pkl, experiment_config.yaml, inference_benchmark.csv.
No ground-truth labels are used here (pure inference); evaluation is done by evaluate_baseline.py.
"""
import argparse
import pickle
import time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.yolo11_baseline import YoloBaseline
from src.analysis.pre_post_nms import extract


def read_split_ids(root, cfg, split):
    return (root / cfg["paths"]["splits_dir"] / f"{split}_ids.txt").read_text().split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--baseline-config", default="configs/baseline.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    dcfg = yaml.safe_load(open(root / args.dataset_config))
    bcfg = yaml.safe_load(open(root / args.baseline_config))
    device = args.device or bcfg["inference"]["device"]
    car_id = bcfg["coco_mapping"]["car_class_id"]
    veh_ids = [int(k) for k in bcfg["coco_mapping"]["vehicle_like_ids"]]
    floor = bcfg["inference"]["low_conf_floor"]
    cand_floor = bcfg["inference"].get("candidate_floor", floor)
    nms_iou = bcfg["inference"]["nms_iou_threshold"]
    max_det = bcfg["inference"]["max_det"]
    imgsz = bcfg["model"]["imgsz"]
    out = root / bcfg["experiment"]["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    model = YoloBaseline(str(root / bcfg["model"]["weights"]
                             if (root / bcfg["model"]["weights"]).exists()
                             else bcfg["model"]["weights"]), imgsz, device)
    print(f"[run] device={device} stats={model.model_stats()}")

    img_dir = root / dcfg["paths"]["raw_images_train"]
    ids = read_split_ids(root, dcfg, args.split)
    if args.limit:
        ids = ids[: args.limit]
    print(f"[run] split={args.split} frames={len(ids)} floor={floor}")

    preds = {}
    t0 = time.time()
    for i, fid in enumerate(ids):
        e = extract(model, str(img_dir / f"{fid}.png"), classes=veh_ids,
                    car_id=car_id, conf_floor=floor, nms_iou=nms_iou, max_det=max_det,
                    cand_floor=cand_floor)
        car = e["post_cls"] == car_id
        veh = np.isin(e["post_cls"], [v for v in veh_ids if v != car_id])
        preds[fid] = {
            "car_boxes": e["post_boxes"][car].astype(np.float32),
            "car_conf": e["post_conf"][car].astype(np.float32),
            "veh_boxes": e["post_boxes"][veh].astype(np.float32),
            "veh_conf": e["post_conf"][veh].astype(np.float32),
            "veh_cls": e["post_cls"][veh].astype(np.int16),
            "cand_boxes": e["cand_boxes"].astype(np.float32),
            "cand_conf": e["cand_conf"].astype(np.float32),
        }
        if (i + 1) % 200 == 0:
            print(f"  ...{i + 1}/{len(ids)}  ({(time.time()-t0)/(i+1)*1000:.0f} ms/img)")
    with open(out / f"predictions_{args.split}.pkl", "wb") as f:
        pickle.dump(preds, f)
    print(f"[run] wrote predictions_{args.split}.pkl ({len(preds)} frames, "
          f"{(time.time()-t0):.1f}s total)")

    with open(out / "experiment_config.yaml", "w") as f:
        yaml.safe_dump({"dataset": dcfg, "baseline": bcfg,
                        "device": device, "split": args.split,
                        "n_frames": len(ids)}, f, sort_keys=False)

    if args.benchmark:
        benchmark(model, img_dir, ids, bcfg, veh_ids, car_id, device, out)


def benchmark(model, img_dir, ids, bcfg, veh_ids, car_id, device, out):
    warm = bcfg["benchmark"]["warmup"]; iters = bcfg["benchmark"]["iters"]
    sample = [str(img_dir / f"{fid}.png") for fid in ids[: warm + iters]]
    pre, inf, post = [], [], []
    for k, p in enumerate(sample):
        t, hw, im0 = model.preprocess(p)
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()
        ta = time.perf_counter()
        raw = model.forward_raw(t)
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()
        tb = time.perf_counter()
        from src.analysis.pre_post_nms import extract as _ex  # noqa
        from ultralytics.utils.nms import non_max_suppression
        _ = non_max_suppression(raw, bcfg["inference"]["low_conf_floor"],
                                bcfg["inference"]["nms_iou_threshold"],
                                classes=veh_ids, max_det=bcfg["inference"]["max_det"])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        tc = time.perf_counter()
        if k >= warm:
            inf.append((tb - ta) * 1000); post.append((tc - tb) * 1000)
    inf = np.array(inf); post = np.array(post)
    e2e = inf + post
    peak = (torch.mps.driver_allocated_memory() / 1e6) if device == "mps" else float("nan")
    row = {
        "device": device, "precision": "fp32", "imgsz": bcfg["model"]["imgsz"],
        "batch": 1, "warmup": warm, "iters": len(inf),
        "parameters_M": model.model_stats()["parameters_M"],
        "gflops": model.model_stats()["gflops"],
        "model_size_MB": round(Path(bcfg["model"]["weights"]).stat().st_size / 1e6, 2)
            if Path(bcfg["model"]["weights"]).exists() else float("nan"),
        "inference_ms_mean": round(float(inf.mean()), 2),
        "inference_ms_std": round(float(inf.std()), 2),
        "postprocess_ms_mean": round(float(post.mean()), 2),
        "end_to_end_ms_mean": round(float(e2e.mean()), 2),
        "fps_inference_only": round(1000 / inf.mean(), 1),
        "fps_end_to_end": round(1000 / e2e.mean(), 1),
        "peak_gpu_mem_MB": round(peak, 1),
    }
    pd.DataFrame([row]).to_csv(out / "inference_benchmark.csv", index=False)
    print("[benchmark]", row)


if __name__ == "__main__":
    main()
