# Experiment A — Research Interpretation (Section 12)

> All numbers below come from the **actual** pipeline run on the KITTI test split (1,123
> frames, 4,167 GT cars) with COCO-pretrained YOLO11n, conf=0.25, match IoU=0.5. Observed
> results and inferred causes are kept separate. **Critical confound:** Experiment A uses
> COCO weights with **no KITTI fine-tuning**, so absolute misses conflate occlusion with
> COCO→KITTI domain shift. *Relative* degradation across occlusion levels (measured within
> one model) is the trustworthy signal; absolute values will improve after Experiment B.

## Q1 — How often does car occlusion occur in KITTI?
**Frequently.** Of 28,742 labeled cars: L0 46.8%, L1 28.5%, L2 21.5%, L3(unknown) 3.2%.
→ ~50% of cars are occluded (L1+L2). Separately, 48.3% of images (3,613/7,481) contain at
least one car–car bounding-box overlap; 16,539/80,928 car pairs overlap. (Observed.)

## Q2 — Does performance degrade as occlusion increases?
**Yes, monotonically.** Recall L0 0.881 → L1 0.709 → L2 0.416; AP50 0.862 → 0.648 → 0.286;
avg detection confidence 0.701 → 0.632 → 0.513; avg matched IoU 0.827 → 0.750 → 0.642.
So detection rate, ranking quality (AP), confidence, AND localization all worsen. (Observed.)

## Q3 — Recall gap, non-occluded vs occluded?
L0 0.881 vs L2 0.416 = **46.5 pp**; vs all-occluded (L1+L2) 0.597 = 28.4 pp; vs L1 0.709 =
17.2 pp. **Size-controlled** (cars 40–70 px tall): L0 0.981 → L1 0.819 → L2 0.495 — the gap
persists at fixed object size, and occluded cars are not smaller (median height 48.7/43.4/
44.2 px). → Occlusion is an **independent** driver, not a small-object artifact. (Observed.)

## Q4 — How often is only one of two overlapping cars detected?
**Common, and it worsens with overlap.** Overlap-pair recall (both detected) falls
0.54→0.56→0.50→0.32→0.20 across IoU bins 0 / <0.1 / 0.1–0.3 / 0.3–0.5 / ≥0.5. At IoU≥0.5
only 18/92 pairs (19.6%) have both detected, 58 (63%) exactly one — of which 56 are
merge-suspect (one prediction covering both) — and 16 none. (Observed.)

## Q5 — Main failure cause: feature / confidence / localization / NMS?
**Primarily confidence (scoring), secondarily localization, with NMS/merge concentrated in
dense overlap.** Of 1,102 missed cars: low_confidence 716 (65%), localization 235 (21%),
merge_like 73 (7%), nms_suppression 56 (5%), classification 9, detection_candidate only 13
(1.2%). → The backbone *proposes* a well-localized box on ~99% of missed cars; it simply
scores occluded cars below threshold. merge_like/nms_suppression rise steeply with
occlusion (merge L0→L2: 1→10→56) and dominate the high-overlap pairs. (Observed counts;
"confidence is the bottleneck" is the inferred conclusion.)

## Q6 — Architecture change, or training/post-processing?
Evidence points to **training strategy + post-processing FIRST**, architecture second:
- 99% of misses already have a candidate → representation is largely adequate; the gap is
  confidence calibration under occlusion (loss / label-assignment / threshold).
- Overlap misses are suppression/merge driven → Soft-NMS or occlusion-aware NMS is a cheap,
  architecture-free lever.
- Architecture (occlusion-aware features/attention) is best justified for the L2 regime
  (AP 0.286) and the localization bucket, where IoU quality itself degrades.
This is an **inference pending Experiment B** — fine-tuning must first remove the domain-shift
confound before attributing anything to the YOLO11 architecture.

## Q7 — Does this support the need for occlusion-robust research?
**Yes.** A clean, size-independent, monotonic occlusion→performance degradation and a
specific dominant failure mode (confidence collapse under occlusion + merge/suppression in
overlap) give a quantified, defensible motivation.

## Q8 — What additional experiments are needed?
1. **Experiment B (KITTI fine-tuning)** — mandatory to separate occlusion effects from
   COCO→KITTI domain shift and re-measure the occlusion gap in-domain.
2. Confidence-threshold and **Soft-NMS / occlusion-aware NMS** ablations (cheap levers for
   the low_confidence + merge/nms buckets).
3. Loss / label-assignment study targeting occluded positives (confidence calibration).
4. Joint size×occlusion analysis already started (size_confound_analysis.csv) — extend to AP.
5. Hardware calibration for training wall-clock (below).

---

# Experiment B — plan, compute, and time estimate (pre-run report)

**Prepared and ready** (same test split + evaluation as A):
- Data config: `configs/kitti_yolo.yaml`; splits: train 5,236 / val 1,122 / test 1,123
  (seed 42). YOLO labels: `data/processed/labels` (Car→0). Launch:
  `.venv/bin/python scripts/train_baseline.py --run --epochs 100 --batch 8`.

**Measured compute facts (this machine, Apple M2, 8 GB, MPS):**
- Model: 2.62 M params, 6.67 GFLOPs, 5.61 MB. Inference fwd 33.6 ms/img (bs=1), peak ~120 MB.
- A clean training-step (fwd+bwd) micro-benchmark **could not complete in-session**: on 8 GB
  the first MPS backward triggers long kernel compilation and memory swapping (warmup
  exceeded 150 s). This is itself a finding.

**Estimate & recommendation:**
- On this 8 GB M2 via MPS, 100-epoch fine-tuning of YOLO11n on 5,236 images is expected to
  take **many hours to ~1+ day**, and batch ≥16 risks out-of-memory/heavy swap. Not practical
  here for iterative research.
- **Recommended:** run Experiment B on a CUDA GPU (e.g., T4/RTX 3090), where YOLO11n/KITTI
  100 epochs typically finishes in ~1–2 h. If constrained to this Mac: batch 8, imgsz 640,
  consider freezing the backbone and/or 30–50 epochs, and first do a **1-epoch calibration**
  (`--epochs 1`) to read Ultralytics' reported per-epoch time and ETA before committing.
