# Experiment A vs B — Comparison

- A = `experiments/a_cuda` | B = `experiments/yolo11n_finetune/eval` (same Test split + evaluation code)

## Overall metrics

| metric    |   experiment_A |   experiment_B |   delta_B_minus_A |
|:----------|---------------:|---------------:|------------------:|
| precision |         0.6903 |         0.9044 |            0.2141 |
| recall    |         0.7351 |         0.9472 |            0.2121 |
| f1        |         0.712  |         0.9253 |            0.2133 |
| AP50      |         0.7646 |         0.9677 |            0.2031 |
| AP75      |         0.4313 |         0.908  |            0.4767 |
| mAP50_95  |         0.4239 |         0.8051 |            0.3812 |
| TP        |      3063      |      3947      |          884      |
| FP        |      1374      |       417      |         -957      |
| FN        |      1104      |       220      |         -884      |
| miss_rate |         0.2649 |         0.0528 |           -0.2121 |

## Occlusion-level (Recall / Miss / AP50)

| group                   |   A_recall |   A_miss_rate |     A_ap50 |   B_recall |   B_miss_rate |     B_ap50 |   delta_recall |   delta_miss_rate |   delta_ap50 |
|:------------------------|-----------:|--------------:|-----------:|-----------:|--------------:|-----------:|---------------:|------------------:|-------------:|
| Non-Occluded (L0)       |   0.88014  |      0.11986  |   0.862337 |   0.982447 |     0.0175527 |   0.982404 |         0.1023 |           -0.1023 |       0.1201 |
| Partially Occluded (L1) |   0.708104 |      0.291896 |   0.647416 |   0.958301 |     0.0416994 |   0.957845 |         0.2502 |           -0.2502 |       0.3104 |
| Largely Occluded (L2)   |   0.417092 |      0.582908 |   0.285862 |   0.855867 |     0.144133  |   0.847939 |         0.4388 |           -0.4388 |       0.5621 |
| All Occluded (L1+L2)    |   0.59708  |      0.40292  | nan        |   0.919221 |     0.0807786 | nan        |         0.3221 |           -0.3221 |     nan      |