# Experiment A vs B — Comparison

> **Experiment B has NOT been run yet.** B columns are `not_run`; no numbers are fabricated. Re-run this script after RunPod fine-tuning + evaluation completes.

- A = `experiments/yolo11n_baseline` | B = `experiments/yolo11n_finetune/full` (same Test split + evaluation code)

## Overall metrics

| metric    |   experiment_A | experiment_B   | delta_B_minus_A   |
|:----------|---------------:|:---------------|:------------------|
| precision |         0.6906 | not_run        | n/a               |
| recall    |         0.7355 | not_run        | n/a               |
| f1        |         0.7124 | not_run        | n/a               |
| AP50      |         0.7648 | not_run        | n/a               |
| AP75      |         0.4314 | not_run        | n/a               |
| mAP50_95  |         0.424  | not_run        | n/a               |
| TP        |      3065      | not_run        | n/a               |
| FP        |      1373      | not_run        | n/a               |
| FN        |      1102      | not_run        | n/a               |
| miss_rate |         0.2645 | not_run        | n/a               |

## Occlusion-level (Recall / Miss / AP50)

| group                   |   A_recall |   A_miss_rate |     A_ap50 | B_recall   | B_miss_rate   | B_ap50   |
|:------------------------|-----------:|--------------:|-----------:|:-----------|:--------------|:---------|
| Non-Occluded (L0)       |   0.881143 |      0.118857 |   0.86247  | not_run    | not_run       | not_run  |
| Partially Occluded (L1) |   0.708891 |      0.291109 |   0.648424 | not_run    | not_run       | not_run  |
| Largely Occluded (L2)   |   0.415816 |      0.584184 |   0.285606 | not_run    | not_run       | not_run  |
| All Occluded (L1+L2)    |   0.59708  |      0.40292  | nan        | not_run    | not_run       | not_run  |

## Metrics pending Experiment B (same procedure as A)

- Size x Occlusion, GT Pair-IoU Recall, Confidence distribution, failure-type distribution, inference latency/FPS. Efficiency must be compared on IDENTICAL hardware/precision/batch.
