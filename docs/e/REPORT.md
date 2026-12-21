# Experiment E 결과 (#38)

B2 640 학습 가중치 고정. CPU FP32 10,116회, PyTorch 2.5.1. 동일한 Validation 1,124장, Car 4,385개, 원본 높이 기준 Small L2 400개(8 drives), 아래 두 하위군 82개와 318개. Test 미사용. [사전 규약](PLAN.md)을 적용했다.

|입력|Recall %|Small L2 % ± SD|L2 <25 %|L2 [25,40) %|AP50 %|mAP50–95 %|Pair %|FPPI|GFLOPs|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|640|79.98|46.58 ± 1.94|22.76|52.73|84.16|57.79|49.47|0.8894|6.57|
|800|82.08|51.08 ± 2.88|34.55|55.35|86.38|60.89|53.84|0.8900|10.32|
|960|83.48|52.83 ± 1.51|39.84|56.18|87.23|62.07|54.91|0.9786|14.95|

전부 2,604,883 Parameters. THOP 추정 연산량은 1.57배와 2.28배. AP는 threshold 적용 전 전체 Validation Custom AP다. D와 비교할 때 CPU 재추론과 주행별 threshold 차이를 고려한다. GPU Latency 및 Peak VRAM은 모두 미측정. 별도 승인 후 scripts/e_gpu.py로 동일 GPU FP32 batch 1 forward 50회 예열, 500회 동기화 측정한다.

## 판단

- 3개 선택 구간 모두 960을 택했다. 평가에서 640 대비 Small L2 +6.25%p (paired drive 95% CI −1.17~10.08), FPPI +0.0893으로 사전 허용차 초과. 선택 정책 채택 보류.
- 사전에 고정한 800 비교는 +4.50%p (0.77~6.26), drive 하나씩 제외하면 +3.51~4.95. seed별 +2.25, +9.00, +2.25로 편차가 있다. 평균 FPPI 차이 +0.0006이나 CI −0.0546~0.0484로 동등성 입증은 어렵고 seed 123과 2026은 절대 차이 0.02 초과. 세 입력 모두 평가 FPPI가 calibration 목표보다 높다.
- 800의 <25 효과 +11.79%p는 6개 drive에 한정되고 CI 하한이 약 0이다. 25≤h<40 효과 +2.62%p의 CI도 0을 포함한다. 하위군 차이는 탐색적이다. 분모가 없는 bootstrap 표본은 제외했다. 다중 비교 보정 전이며 세 seed를 독립 GT로 세지 않았다.
- 800은 추가 Teacher 검증 후보로만 둔다. 평가 결과를 본 뒤 선택 정책을 800으로 바꿔 성공으로 집계하지 않는다. 별도 미사용 주행에서 FPPI와 추가 정탐 재현, Student 오류와의 상보성, 경계 마스크 누락 편향 및 실제 증류 이득 검증이 필요하다. 고해상도 재학습과 F3는 수행하지 않았다.

## 재현

저장소 루트에서 신뢰할 수 있는 로컬 B2 백업과 빈 outputs/e로 시작한다. 기존 캐시는 cache.sha256으로 검증 후 재사용한다. 원본과 예측은 비공개 유지.

```sh
.venv/bin/python -m scripts.e_infer
.venv/bin/python -m scripts.e_eval
.venv/bin/python -m pytest -q tests/test_e.py tests/test_d_eval.py
```

테스트 7건 통과. metrics.csv는 seed별 결과, summary.csv는 평균과 표본 SD, folds.csv는 threshold와 선택 결과, drives.csv는 주행별 분자·분모, paired.csv는 640 대비 효과다. selected 행은 운영점 지표만 제공한다. seconds는 전처리와 후처리를 포함한 로컬 실행 시간이다.
