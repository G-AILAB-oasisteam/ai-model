# yolo11n_finetune KITTI evaluation

Car class 0. Van and DontCare are neutral.

- Test frames: 1123 | GT cars: 4167 | conf=0.25 | NMS IoU=0.7 | match IoU=0.5

## 1. Overall detection performance

| P | R | F1 | AP50 | AP75 | mAP50-95 | TP | FP | FN | MissRate |
|---|---|---|---|---|---|---|---|---|---|
| 0.9044 | 0.9472 | 0.9253 | 0.9677 | 0.908 | 0.8051 | 3947 | 417 | 220 | 0.0528 |

## 2. Occlusion-level performance

| group                   |   gt_count |   tp |   fn |   recall |   miss_rate |   avg_detection_confidence |   avg_matched_iou |       ap50 |
|:------------------------|-----------:|-----:|-----:|---------:|------------:|---------------------------:|------------------:|-----------:|
| Non-Occluded (L0)       |       1994 | 1959 |   35 | 0.982447 |   0.0175527 |                   0.881673 |          0.923367 |   0.982404 |
| Partially Occluded (L1) |       1271 | 1218 |   53 | 0.958301 |   0.0416994 |                   0.835876 |          0.893218 |   0.957845 |
| Largely Occluded (L2)   |        784 |  671 |  113 | 0.855867 |   0.144133  |                   0.733908 |          0.859272 |   0.847939 |
| All Occluded (L1+L2)    |       2055 | 1889 |  166 | 0.919221 |   0.0807786 |                   0.799656 |          0.88116  | nan        |

## 3. Vehicle-overlap pair recall

| iou_bin      |   pairs |   both_detected |   one_detected |   none_detected |   overlap_pair_recall |   pair_miss_rate |   shared_box_pairs |
|:-------------|--------:|----------------:|---------------:|----------------:|----------------------:|-----------------:|-------------------:|
| IoU=0        |    8956 |            7863 |           1057 |              36 |                0.878  |           0.122  |                  0 |
| 0<IoU<0.1    |     855 |             778 |             77 |               0 |                0.9099 |           0.0901 |                  0 |
| 0.1<=IoU<0.3 |     918 |             820 |             95 |               3 |                0.8932 |           0.1068 |                  6 |
| 0.3<=IoU<0.5 |     368 |             312 |             50 |               6 |                0.8478 |           0.1522 |                 66 |
| IoU>=0.5     |      92 |              69 |             21 |               2 |                0.75   |           0.25   |                 86 |

## 4. Failure-type distribution (missed cars)

Total missed cars = 220

| failure_type | count | ratio |
|---|---|---|
| merge_like | 24 | 0.1091 |
| classification | 0 | 0.0 |
| nms_suppression | 10 | 0.0455 |
| low_confidence | 158 | 0.7182 |
| localization | 23 | 0.1045 |
| detection_candidate | 5 | 0.0227 |

## 5. AP by IoU threshold

| IoU | AP |
|---|---|
| 0.5 | 0.9677 |
| 0.55 | 0.9672 |
| 0.6 | 0.9597 |
| 0.65 | 0.9557 |
| 0.7 | 0.9382 |
| 0.75 | 0.908 |
| 0.8 | 0.8639 |
| 0.85 | 0.7646 |
| 0.9 | 0.5586 |
| 0.95 | 0.1672 |