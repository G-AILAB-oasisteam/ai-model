# RunPod — Experiment B (YOLO11n KITTI Fine-tuning) Guide

Experiment B fine-tunes the COCO-pretrained YOLO11n on the KITTI **train** split and evaluates
on the **same Test split + evaluation code** as Experiment A. Run this on a RunPod NVIDIA CUDA
GPU; do **not** run full training on the Mac (MPS / 8 GB is impractical).

## 0. Recommended pod
- **GPU**: RTX 4090 or RTX 3090 (24 GB VRAM). YOLO11n is tiny (2.62 M params); 24 GB is ample.
- **Image**: a CUDA 12.1 PyTorch template (e.g. `runpod/pytorch:2.x-cu121`).
- **Persistent Volume**: mount at `/workspace` so dataset + weights survive pod restarts.
- **Reproducibility**: torch 2.5.1 / torchvision 0.20.1 / ultralytics 8.4.236 / seed 42
  (see `requirements-cuda.txt`, `configs/train.yaml`).

## Step 1 — Environment setup
```bash
cd /workspace
git clone https://github.com/G-AILAB-oasisteam/ai-model.git
cd ai-model
bash scripts/runpod_setup.sh          # installs cu121 torch + ultralytics, verifies GPU/CUDA
source .venv/bin/activate
```

## Step 2 — Dataset + validation
KITTI is NOT in the repo (`data/` is git-ignored; do not redistribute). Obtain it on the pod:
- Option A (recommended): download from the official KITTI site onto the Persistent Volume
  (`data_object_image_2.zip`, `data_object_label_2.zip`) and unzip to match:
  `data/data_object_image_2/training/image_2/*.png` and `data/training/label_2/*.txt`.
- Option B: upload your local `data/` via `runpodctl send` / `scp`.
```bash
find data -name '._*' -delete           # strip macOS AppleDouble files if uploaded from a Mac
python scripts/prepare_dataset.py        # KITTI->YOLO + metadata + seeded split + configs/kitti_yolo.yaml
python scripts/validate_dataset.py       # paths / counts / split / integrity  -> RESULT: OK
```
> The split is deterministic (seed 42), so train/val/test match Experiment A exactly.

## Step 3 — Smoke test
```bash
python scripts/smoke_test.py             # CUDA + model load + 1 fwd+bwd + image read  -> RESULT: OK
```

## Step 4 — 1-epoch calibration (separate dir)
```bash
python scripts/train_baseline.py --calibrate   # -> experiments/yolo11n_finetune/calibrate/
```
Watch in a second shell: `watch -n2 nvidia-smi`. Record from the Ultralytics log + nvidia-smi:
- epoch wall-clock (s), peak VRAM (GB), GPU utilization (%), any OOM/errors, batch adequacy.
- **Cost formula**: `total_cost ~= (epoch_seconds * EPOCHS / 3600) * pod_hourly_rate`.
  Example: 60 s/epoch * 100 ~= 1.7 h; at ~$0.7/h ~= $1.2 (verify current RunPod pricing).
- If OOM: lower `batch` in `configs/train.yaml` (16 -> 8). Calibration output is discarded; full
  training restarts from the **original** `yolo11n.pt` (not the calibration checkpoint).

## Step 5 — Full fine-tuning
```bash
python scripts/train_baseline.py --run          # 100 epochs, AMP, early-stop patience=20
# resume after an interruption:
python scripts/train_baseline.py --resume experiments/yolo11n_finetune/full/weights/last.pt
```
Outputs: `experiments/yolo11n_finetune/full/weights/{best,last}.pt` (best = best val mAP,
selected on validation), checkpoints every 10 epochs, logs/plots in the run dir.

## Step 6 — Evaluation (identical to Experiment A)
```bash
# inference on the SAME test split with the fine-tuned single-class (Car=0) weight
python scripts/run_baseline.py --baseline-config configs/baseline_finetuned.yaml --split test --benchmark
python scripts/evaluate_baseline.py --baseline-config configs/baseline_finetuned.yaml --split test
# A vs B comparison report
python scripts/compare_experiments.py \
  --exp-a experiments/yolo11n_baseline --exp-b experiments/yolo11n_finetune/eval
```
> Efficiency numbers (latency/FPS) are only comparable A-vs-B on identical hardware/precision/
> batch — re-measure Experiment A on the same pod for a fair efficiency comparison.

## Download results back
```bash
runpodctl send experiments/yolo11n_finetune/eval experiments/comparison   # or scp / zip
```
