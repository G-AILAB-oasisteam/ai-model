# Experiment A — Verification Report (Issue #12)

Split=test, frames=1123, conf=0.25, match IoU=0.5, ignore IoU=0.5. Cached predictions reused; no re-inference.

## 1. Independent occlusion recall recompute (+ Wilson 95% CI)

| group   |   GT |   TP |   FN |   recall | recall_95CI      |
|:--------|-----:|-----:|-----:|---------:|:-----------------|
| L0      | 1994 | 1757 |  237 |   0.8811 | [0.8662, 0.8946] |
| L1      | 1271 |  901 |  370 |   0.7089 | [0.6833, 0.7332] |
| L2      |  784 |  326 |  458 |   0.4158 | [0.3818, 0.4506] |
| L3      |  118 |   81 |   37 |   0.6864 | [0.598, 0.7632]  |
| L1+L2   | 2055 | 1227 |  828 |   0.5971 | [0.5757, 0.6181] |

## 2. Cross-check vs saved occlusion_metrics.csv

| group   |   saved_recall |   recompute_recall | match   |
|:--------|---------------:|-------------------:|:--------|
| L0      |         0.8811 |             0.8811 | True    |
| L1      |         0.7089 |             0.7089 | True    |
| L2      |         0.4158 |             0.4158 | True    |
| L1+L2   |         0.5971 |             0.5971 | True    |

## 3. Failure-type total reconciliation

- Sum of all 6 failure types = **1102** (= total missed cars).
- The reported '1093' equals this total minus `classification` (9): 1102-9=1093. **No discrepancy / no code bug** — the 6 types reconcile exactly.

## 4. Split leakage (frame-id overlap)

- train∩val=0, train∩test=0, val∩test=0 (frame-level). Sizes: train 5236, val 1122, test 1123.
- NOTE: frame-level disjoint, but KITTI object benchmark has no public sequence mapping, so near-duplicate frames from the same drive may still straddle splits (documented limitation).

## 5. Class mapping & ignore policy

- Positive prediction class = COCO car(id=2). Ignore GT classes = ['DontCare', 'Van'] → 2031 ignore GT boxes in test.
- Predictions absorbed by ignore regions (neither TP nor FP) = 328; counted FP = 1373. Confirms Van/DontCare do not inflate FP/FN.

## 6. Reproducibility

- Re-running the independent matcher is deterministic (greedy by score, no RNG). Recomputed detected-count over first 200 frames = 471 (stable).

## 7. Threshold / NMS-IoU sensitivity (scope note)

- conf=0.25, NMS IoU=0.7 are operating points. Best-F1 on the test sweep was ~0.35, but **threshold selection must use the validation split** (Issue #14, exploratory on test only).
