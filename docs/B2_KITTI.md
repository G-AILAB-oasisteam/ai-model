# KITTI 2D Car AP_R40 검증

[공식 ZIP](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip)을 outputs/review/devkit.zip 에 보관한다. scripts/b2_kitti.py는 SHA-256 일치 여부를 검사한다. 시스템 C++17 컴파일러와 NumPy가 필요하다. ZIP과 임시 소스 및 실행 파일은 Git에 넣지 않는다.

```sh
.venv/bin/python scripts/b2_kitti.py --pred experiments/yolo11n_finetune/eval/predictions_test.pkl --ids data/splits/test_ids.txt --out outputs/review/kitti_b.json
.venv/bin/python -m pytest -q tests/test_b2_kitti.py
```

신뢰하는 로컬 예측 캐시만 사용한다. 위 예시는 과거 B 회귀 검증이다. A2/B2에서는 반드시 해당 캐시와 동결한 새 테스트 ID 목록을 함께 지정한다.

[공식 2D 평가](https://www.cvlibs.net/datasets/kitti/eval_object.php)의 Car 기준을 적용한다. devkit cpp/evaluate_object.cpp에서 3D·BEV와 서버 파일 순회, 플롯을 제외하고 원본 loadGroundtruth, cleanData, imageBoxOverlap, getThresholds, computeStatistics, eval_class를 직접 컴파일한다. 각 난이도의 정밀도 41개를 공식 saveStats 출력과 반올림 오차 내 대조하고, 첫 점을 제외한 40개 산술평균을 0~1 단위로 기록한다. GT 최소 높이 경계와 검출 박스 높이 처리는 그대로 유지한다.

| 난이도 | GT 높이 기준 px | 최대 가림 | 최대 절단 |
|---|---:|---:|---:|
| Easy | 40 | 0 | 0.15 |
| Moderate | 25 | 1 | 0.30 |
| Hard | 25 | 2 | 0.50 |

Car IoU >0.7 기준이다. Van과 난이도 밖 Car는 매칭에 참여할 수 있으나 정답에 산입하지 않는다. DontCare는 잔여 검출 중 교차 면적을 검출 면적으로 나눈 값이 기준을 넘는 경우 FP를 차감한다. Custom 평가의 IoU 0.5 무시 규칙과 다르다. 캐시에 남은 NMS 후 박스 전체를 사용하므로 기존 캐시의 하한 0.01 및 최대 300개 조건이 적용된다. 자체 분할의 내부 측정이며 공식 서버 성적이 아니다.

검증에서 Van 및 큰 DontCare 영역 안에 고득점 박스가 있는 80장 합성 사례는 모든 난이도에서 AP 1.0이었다. 기존 B 내부 테스트 1,123장의 Easy/Moderate/Hard는 각각 0.997926, 0.985019, 0.956164였다. 이 수치는 B2 결과나 분할 선택 근거로 쓰지 않는다.
