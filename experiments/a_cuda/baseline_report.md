# yolo11n_baseline KITTI evaluation

Car class 2. Van and DontCare are neutral.

- Test frames: 1123 | GT cars: 4167 | conf=0.25 | NMS IoU=0.7 | match IoU=0.5

## 1. Overall detection performance

| P | R | F1 | AP50 | AP75 | mAP50-95 | TP | FP | FN | MissRate |
|---|---|---|---|---|---|---|---|---|---|
| 0.6903 | 0.7351 | 0.712 | 0.7646 | 0.4313 | 0.4239 | 3063 | 1374 | 1104 | 0.2649 |

## 2. Occlusion-level performance

| group                   |   gt_count |   tp |   fn |   recall |   miss_rate |   avg_detection_confidence |   avg_matched_iou |       ap50 |
|:------------------------|-----------:|-----:|-----:|---------:|------------:|---------------------------:|------------------:|-----------:|
| Non-Occluded (L0)       |       1994 | 1755 |  239 | 0.88014  |    0.11986  |                   0.701588 |          0.826926 |   0.862337 |
| Partially Occluded (L1) |       1271 |  900 |  371 | 0.708104 |    0.291896 |                   0.632189 |          0.749976 |   0.647416 |
| Largely Occluded (L2)   |        784 |  327 |  457 | 0.417092 |    0.582908 |                   0.512616 |          0.641224 |   0.285862 |
| All Occluded (L1+L2)    |       2055 | 1227 |  828 | 0.59708  |    0.40292  |                   0.600323 |          0.720994 | nan        |

## 3. Vehicle-overlap pair recall

| iou_bin      |   pairs |   both_detected |   one_detected |   none_detected |   overlap_pair_recall |   pair_miss_rate |   shared_box_pairs |
|:-------------|--------:|----------------:|---------------:|----------------:|----------------------:|-----------------:|-------------------:|
| IoU=0        |    8956 |            4794 |           3382 |             780 |                0.5353 |           0.4647 |                  0 |
| 0<IoU<0.1    |     855 |             478 |            319 |              58 |                0.5591 |           0.4409 |                  0 |
| 0.1<=IoU<0.3 |     918 |             462 |            356 |             100 |                0.5033 |           0.4967 |                  6 |
| 0.3<=IoU<0.5 |     368 |             119 |            204 |              45 |                0.3234 |           0.6766 |                 68 |
| IoU>=0.5     |      92 |              19 |             57 |              16 |                0.2065 |           0.7935 |                 56 |

## 4. Failure-type distribution (missed cars)

Total missed cars = 1104

| failure_type | count | ratio |
|---|---|---|
| merge_like | 72 | 0.0652 |
| classification | 9 | 0.0082 |
| nms_suppression | 57 | 0.0516 |
| low_confidence | 718 | 0.6504 |
| localization | 235 | 0.2129 |
| detection_candidate | 13 | 0.0118 |

## 5. AP by IoU threshold

| IoU | AP |
|---|---|
| 0.5 | 0.7646 |
| 0.55 | 0.723 |
| 0.6 | 0.6693 |
| 0.65 | 0.6045 |
| 0.7 | 0.5246 |
| 0.75 | 0.4313 |
| 0.8 | 0.3069 |
| 0.85 | 0.1679 |
| 0.9 | 0.0421 |
| 0.95 | 0.0052 |