# YOLO11n Baseline — KITTI Car Occlusion Failure Analysis

Reproducible research pipeline evaluating a **COCO-pretrained YOLO11n** on KITTI and
diagnosing *why* partially/largely occluded cars are missed — the evidence base for a
later occlusion-robust lightweight detector (KCI paper).

## Environment (verified)
- macOS 26.2, Apple M2, 8 GB RAM, MPS (Metal). Python 3.12.2.
- PyTorch 2.5.1 (MPS), Ultralytics 8.4.236. See `requirements.txt`.
- Setup: `python -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt`

## Experiments
- **A (implemented + run):** COCO-pretrained YOLO11n, *no fine-tuning*, inference on KITTI.
- **B (prepared):** fine-tune on KITTI train split. `scripts/train_baseline.py` is a dry-run
  estimator by default (`--run` to train). Both share the **same test split + evaluation**.

## Pipeline (config-driven; no hardcoded paths)
```
.venv/bin/python scripts/prepare_dataset.py        # KITTI->YOLO + metadata + seeded split
.venv/bin/python scripts/analyze_dataset.py        # Section 3.1 statistics + figures
.venv/bin/python scripts/run_baseline.py --split test --benchmark   # Experiment A inference
.venv/bin/python scripts/evaluate_baseline.py --split test          # metrics/occlusion/overlap/failure
.venv/bin/python scripts/train_baseline.py                          # Experiment B estimate (--run to train)
```
All tunables live in `configs/dataset.yaml` and `configs/baseline.yaml`.

## Key methodology decisions
- **Input:** square 640x640 letterbox (matches spec). A single forward feeds both pre-NMS
  candidates and post-NMS detections, so NMS-failure analysis is internally consistent.
- **Class policy (Car eval):** target=`Car`; `Van`/`DontCare` are **ignore** (neutral — a
  prediction on them is neither TP nor FP, KITTI convention); other classes are background.
  COCO `car`(2) = positive; `truck`(7)/`bus`(5) retained only for classification-failure analysis.
- **Occlusion levels** use KITTI annotation column (0/1/2; L3=unknown reported separately,
  excluded from main comparison; occ=-1 marks DontCare). Bounding-box IoU is analyzed
  **separately** from occlusion level and never used as a proxy for it.
- **Matching:** strict one-to-one, greedy by descending confidence. No prediction matches two GTs.
- **Metrics:** Precision/Recall/F1 at operating conf; AP via COCO 101-point interpolation;
  AP50/AP75/mAP50-95. No True-Negative / accuracy (undefined for detection).
- **Per-level AP** ignores other-level cars (so they are not counted as FP for the level).

## Data leakage caveat (important)
KITTI's *object* benchmark frames are shuffled and carry **no public sequence mapping**, so a
true sequence-disjoint split is not possible from this download. The split is a seeded
(`seed=42`) random frame split (70/15/15). Near-duplicate frames from the same drive *may*
therefore straddle splits — a mild optimistic bias for Experiment B. Documented, not hidden.

## Outputs (`experiments/yolo11n_baseline/`)
CSVs: `dataset_statistics`, `occlusion_distribution`, `overall_metrics`, `occlusion_metrics`,
`overlap_metrics`, `failure_analysis`, `per_object_results`, `inference_benchmark`,
`conf_f1_sweep`. Figures: `fig_*.png/.pdf` (300 DPI). Report: `baseline_report.md`.
Qualitative overlays: `qualitative/` (Green=TP, Red=FN, Blue=FP).

Data, weights, venv, and heavy media are git-ignored (`.gitignore`).
