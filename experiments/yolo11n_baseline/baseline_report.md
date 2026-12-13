# YOLO11n Baseline on KITTI — Car Occlusion Failure Analysis (Experiment A)

Experiment A = COCO-pretrained YOLO11n, **zero KITTI fine-tuning**, square 640x640, car=COCO class 2. KITTI ignore policy: Van/DontCare neutral for Car.

- Test frames: 1123 | GT cars: 4167 | conf=0.25 | NMS IoU=0.7 | match IoU=0.5

## 1. Overall detection performance

| P | R | F1 | AP50 | AP75 | mAP50-95 | TP | FP | FN | MissRate |
|---|---|---|---|---|---|---|---|---|---|
| 0.6906 | 0.7355 | 0.7124 | 0.7648 | 0.4314 | 0.424 | 3065 | 1373 | 1102 | 0.2645 |

Best-F1 confidence (sweep) = 0.35

## 2. Occlusion-level performance

| group                   |   gt_count |   tp |   fn |   recall |   miss_rate |   avg_detection_confidence |   avg_matched_iou |       ap50 |
|:------------------------|-----------:|-----:|-----:|---------:|------------:|---------------------------:|------------------:|-----------:|
| Non-Occluded (L0)       |       1994 | 1757 |  237 | 0.881143 |    0.118857 |                   0.701075 |          0.826706 |   0.86247  |
| Partially Occluded (L1) |       1271 |  901 |  370 | 0.708891 |    0.291109 |                   0.63205  |          0.749736 |   0.648424 |
| Largely Occluded (L2)   |        784 |  326 |  458 | 0.415816 |    0.584184 |                   0.513334 |          0.641666 |   0.285606 |
| All Occluded (L1+L2)    |       2055 | 1227 |  828 | 0.59708  |    0.40292  |                   0.600508 |          0.721023 | nan        |

## 3. Vehicle-overlap pair recall

| iou_bin      |   pairs |   both_detected |   one_detected |   none_detected |   overlap_pair_recall |   pair_miss_rate |   merge_suspect(one-only) |
|:-------------|--------:|----------------:|---------------:|----------------:|----------------------:|-----------------:|--------------------------:|
| IoU=0        |    8956 |            4797 |           3378 |             781 |                0.5356 |           0.4644 |                         0 |
| 0<IoU<0.1    |     855 |             478 |            319 |              58 |                0.5591 |           0.4409 |                         0 |
| 0.1<=IoU<0.3 |     918 |             463 |            354 |             101 |                0.5044 |           0.4956 |                         6 |
| 0.3<=IoU<0.5 |     368 |             118 |            205 |              45 |                0.3207 |           0.6793 |                        68 |
| IoU>=0.5     |      92 |              18 |             58 |              16 |                0.1957 |           0.8043 |                        56 |

## 4. Failure-type distribution (missed cars)

Total missed cars = 1102

| failure_type | count | ratio |
|---|---|---|
| merge_like | 73 | 0.0662 |
| classification | 9 | 0.0082 |
| nms_suppression | 56 | 0.0508 |
| low_confidence | 716 | 0.6497 |
| localization | 235 | 0.2132 |
| detection_candidate | 13 | 0.0118 |

## 5. AP by IoU threshold

| IoU | AP |
|---|---|
| 0.5 | 0.7648 |
| 0.55 | 0.7232 |
| 0.6 | 0.6694 |
| 0.65 | 0.6043 |
| 0.7 | 0.5246 |
| 0.75 | 0.4314 |
| 0.8 | 0.3067 |
| 0.85 | 0.1677 |
| 0.9 | 0.0421 |
| 0.95 | 0.0052 |