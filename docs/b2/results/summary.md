# B2 seed estimates

|                          |       mean |       std |
|:-------------------------|-----------:|----------:|
| conf_threshold           |    0.25000 |   0.00000 |
| nms_iou                  |    0.70000 |   0.00000 |
| tp_iou_threshold         |    0.50000 |   0.00000 |
| n_gt_car                 | 4316.00000 |   0.00000 |
| TP                       | 3665.66667 |  16.50253 |
| FP                       |  517.66667 |  73.92113 |
| FN                       |  650.33333 |  16.50253 |
| precision                |    0.87643 |   0.01545 |
| recall                   |    0.84933 |   0.00380 |
| f1                       |    0.86263 |   0.00725 |
| miss_rate                |    0.15067 |   0.00380 |
| AP50                     |    0.88673 |   0.00100 |
| AP75                     |    0.71993 |   0.01033 |
| mAP50_95                 |    0.62650 |   0.00496 |
| imgsz                    |  640.00000 |   0.00000 |
| batch                    |    1.00000 |   0.00000 |
| warmup                   |   10.00000 |   0.00000 |
| iters                    |  100.00000 |   0.00000 |
| parameters_M             |    2.60488 |   0.00000 |
| gflops                   |    6.56714 |   0.00000 |
| model_size_MB            |    5.47000 |   0.00000 |
| inference_ms_mean        |    8.52333 |   0.14978 |
| inference_ms_std         |    0.39333 |   0.20429 |
| postprocess_ms_mean      |    3.22000 |   0.37802 |
| end_to_end_ms_mean       |   11.74000 |   0.25632 |
| fps_inference_only       |  117.36667 |   2.05264 |
| fps_end_to_end           |   85.23333 |   1.86100 |
| peak_gpu_mem_MB          |  nan       | nan       |
| threshold                |    0.22360 |   0.02494 |
| val_FPPI                 |    0.82918 |   0.00267 |
| test_FPPI                |    0.51746 |   0.03406 |
| matched_recall           |    0.85395 |   0.00248 |
| L2_recall                |    0.65455 |   0.01208 |
| L2_budget_recall         |    0.66373 |   0.01291 |
| small_L2_recall          |    0.50636 |   0.01166 |
| small_L2_budget_recall   |    0.51399 |   0.01987 |
| low_share                |    0.53516 |   0.03122 |
| low_count                |  348.33333 |  28.57155 |
| low_with_iou70           |  207.66667 |  22.85461 |
| low_with_weak            |  183.00000 |  20.78461 |
| small_L2_miss            |    0.49364 |   0.01166 |
| small_L2_low             |   87.00000 |  11.26943 |
| val_FP_change_025_to_010 | 1028.33333 | 158.86262 |
| L2_common_gt             |  908.00000 |   0.00000 |
| conflict_gap_raw         |    0.03014 |   0.01195 |
| conflict_gap_adjusted    |   -0.05063 |   0.01727 |
| training_shared          |    0.06333 |   0.00062 |
| TP_score_iou_corr        |    0.55124 |   0.01312 |
| FPPI_gap_vs_val_budget   |   -0.31439 |   0.03406 |
| FPPI_gap_vs_ref          |    0.00179 |   0.03406 |
| outside_tolerance        |    0.66667 |   0.57735 |

## Paired recall differences (B mean minus A2)

| mode       | group                   | comparison   |   gt |   drives |   valid | sparse   |   estimate |       lo |      hi |
|:-----------|:------------------------|:-------------|-----:|---------:|--------:|:---------|-----------:|---------:|--------:|
| fixed      | overall                 | B_mean-a2    | 4316 |       15 |   10000 | False    |    0.08820 |  0.04934 | 0.14855 |
| fixed      | L1+L2                   | B_mean-a2    | 2121 |       13 |   10000 | False    |    0.13217 |  0.07603 | 0.20238 |
| fixed      | L2_small                | B_mean-a2    |  393 |        8 |   10000 | True     |    0.15267 |  0.06273 | 0.23306 |
| fixed      | excluding_near          | B_mean-a2    | 4216 |       13 |   10000 | False    |    0.08302 |  0.04504 | 0.13966 |
| fixed      | small_L2_excluding_near | B_mean-a2    |  393 |        8 |   10000 | True     |    0.15267 |  0.06273 | 0.23306 |
| fixed      | L0                      | B_mean-a2    | 2115 |       15 |   10000 | False    |    0.04303 |  0.02518 | 0.07716 |
| fixed      | L1                      | B_mean-a2    | 1213 |       13 |   10000 | False    |    0.06760 |  0.02287 | 0.12512 |
| fixed      | L2                      | B_mean-a2    |  908 |       11 |   10000 | False    |    0.21843 |  0.11541 | 0.31847 |
| fixed      | L3                      | B_mean-a2    |   80 |        9 |   10000 | True     |    0.11667 | -0.01802 | 0.17216 |
| val_budget | overall                 | B_mean-a2    | 4316 |       15 |   10000 | False    |    0.16327 |  0.12059 | 0.23152 |
| val_budget | L1+L2                   | B_mean-a2    | 2121 |       13 |   10000 | False    |    0.23762 |  0.18491 | 0.31208 |
| val_budget | L2_small                | B_mean-a2    |  393 |        8 |   10000 | True     |    0.29771 |  0.15362 | 0.40800 |
| val_budget | excluding_near          | B_mean-a2    | 4216 |       13 |   10000 | False    |    0.15797 |  0.11608 | 0.22228 |
| val_budget | small_L2_excluding_near | B_mean-a2    |  393 |        8 |   10000 | True     |    0.29771 |  0.15362 | 0.40800 |
| val_budget | L0                      | B_mean-a2    | 2115 |       15 |   10000 | False    |    0.09046 |  0.05334 | 0.13243 |
| val_budget | L1                      | B_mean-a2    | 1213 |       13 |   10000 | False    |    0.15774 |  0.08441 | 0.24757 |
| val_budget | L2                      | B_mean-a2    |  908 |       11 |   10000 | False    |    0.34435 |  0.22628 | 0.44085 |
| val_budget | L3                      | B_mean-a2    |   80 |        9 |   10000 | True     |    0.11667 | -0.01802 | 0.17216 |

See docs/B2_STATS.md for estimands. Always compare achieved FPPI in by_model.csv.
