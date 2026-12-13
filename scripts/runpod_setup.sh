#!/usr/bin/env bash
# Issue #15 — RunPod CUDA environment setup for Experiment B (YOLO11n KITTI fine-tuning).
set -euo pipefail
echo "==== [1/4] GPU / driver ===="
nvidia-smi || { echo "ERROR: nvidia-smi not found — not a CUDA host"; exit 1; }
echo "==== [2/4] venv + install (cu121) ===="
python -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-cuda.txt --extra-index-url https://download.pytorch.org/whl/cu121
echo "==== [3/4] verify torch + CUDA + ultralytics ===="
python - <<'PY'
import torch, ultralytics
assert torch.cuda.is_available(), "CUDA not available after install!"
p = torch.cuda.get_device_properties(0)
print("torch        :", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("GPU          :", p.name)
print("VRAM (GB)    :", round(p.total_memory / 1e9, 1))
print("ultralytics  :", ultralytics.__version__)
PY
echo "==== [4/4] done. Next: scripts/validate_dataset.py ===="
