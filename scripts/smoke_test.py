#!/usr/bin/env python
"""Step 3 (Issue #10) — Smoke test: CUDA, model load, data load, one fwd+bwd step.

Lightweight: confirms the GPU training path works before calibration/full runs.
"""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    import torch
    cfg = yaml.safe_load(open(ROOT / "configs/train.yaml"))
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[smoke] device={dev} | cuda_available={torch.cuda.is_available()}")
    if dev == "cuda":
        print("[smoke] GPU:", torch.cuda.get_device_name(0))

    from ultralytics import YOLO
    model = YOLO(cfg["model"])
    net = model.model.to(dev).train()
    for p in net.parameters():
        p.requires_grad_(True)

    def tensors(o):
        if torch.is_tensor(o):
            return [o]
        if isinstance(o, (list, tuple)):
            r = []; [r.extend(tensors(x)) for x in o]; return r
        if isinstance(o, dict):
            r = []; [r.extend(tensors(v)) for v in o.values()]; return r
        return []

    x = torch.rand(2, 3, cfg["imgsz"], cfg["imgsz"], device=dev)
    out = net(x)
    ts = [t for t in tensors(out) if t.requires_grad and t.is_floating_point()]
    loss = sum((t ** 2).mean() for t in ts)
    loss.backward()
    print(f"[smoke] fwd+bwd OK (grad tensors={len(ts)})")

    # data path check
    import cv2
    dcfg = yaml.safe_load(open(ROOT / "configs/dataset.yaml"))
    img_dir = ROOT / dcfg["paths"]["raw_images_train"]
    sample = sorted(img_dir.glob("*.png"))[:3]
    print(f"[smoke] sample images readable: {sum(cv2.imread(str(s)) is not None for s in sample)}/{len(sample)}")
    print("[smoke] RESULT: OK")


if __name__ == "__main__":
    main()
