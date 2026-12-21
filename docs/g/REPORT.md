# Experiment G 결과

**새 방향 회귀 손실을 개선 모델로 채택하지 않는다.** 경량 제약을 해제하고도 남은 문제는 겹친 두 차량의 안정적인 동시 검출이다. 단기 탐색을 통과했으나 세 seed 정식 비교에서는 특정 seed와 주행에 의존했고 분리 기전의 근거가 약했다.

[실험 전 기준](../../EXPERIMENT_G_PLAN.md) · [구조](ARCHITECTURE.md) · [Ablation](ABLATION.md) · [실패 분석](FAILURE_ANALYSIS.md) · [통계](STATISTICS.md) · [선행연구](RELATED_WORK.md) · [신규성](NOVELTY_ANALYSIS.md) · [이슈](ISSUES.md)

## 주행 분리 Validation

B2 원본의 640 학습 가중치로 입력만 바꾼 두 열과 800으로 새로 학습한 두 열을 구분했다. 아래는 B에서 정한 점수 기준을 전체 Validation에 적용한 세 seed 평균이다. B2의 과거 Test 수치와 직접 비교하지 않는다.

|지표 %|B2 640|B2 800 추론|G0 800 학습|G4 800 학습|
|---|---:|---:|---:|---:|
|Pair Recall|42.32|45.27|46.22 ± 3.44|47.34 ± 5.46|
|한 대만 검출|48.46|46.69|42.61|45.27|
|L2 Recall|52.27|54.79|53.76 ± 3.39|55.25 ± 4.54|
|Small L2|38.67|40.92|35.08|38.75|
|Tiny L2|13.82|23.98|13.01|15.45|
|Recall|76.70|78.68|77.31|77.76|
|Precision|85.55|86.19|85.31|85.86|
|F1|80.88|82.25|81.09|81.59|
|AP50|84.15|86.38|84.73|84.18|
|AP75|65.95|70.53|69.77|70.18|
|mAP50–95|57.80|60.90|60.29|60.29|
|R40 Easy|94.78|94.76|94.65|95.10|
|R40 Moderate|85.09|87.86|86.89|87.64|
|R40 Hard|77.50|81.29|80.27|81.04|
|FPPI (건/장)|0.5053|0.4923|0.5211|0.5012|

고정 Pair +1.12%p로 최소 +2%p 미달, L2 +1.49%p 및 Small L2 +3.67%p. Precision +0.55%p, mAP 차이 −0.0019%p. 평균 FPPI는 차이 허용 범위에 있으나 결과가 seed 및 drive 제외 시 유지되지 않았고 C에서도 두 주지표가 하락했다.

|동일 FPPI 0.79982 진단 %|B2 640|B2 800 추론|G0|G4|
|---|---:|---:|---:|---:|
|Pair Recall|49.94|53.31|52.72|54.73|
|한 대만 검출|43.26|41.55|38.89|40.90|
|L2 Recall|58.92|61.78|59.68|61.59|
|Small L2|46.75|51.08|41.83|47.00|
|Tiny L2|23.98|36.18|19.11|26.02|

F의 CPU 캐시에서는 B2 640 동일 FP Pair가 50.06%였다. G는 CUDA에서 동일 조건으로 새로 예측했고 49.94%였다. 두 결과를 합치지 않았다. G4가 G0보다 높아도 기존 B2 800 추론보다 L2·Small L2·Tiny L2·mAP가 낮아 일괄 대체 근거가 없다.

![학습 구조](results/architecture.png)
![Pair Recall과 FROC](results/pair.png)
![쌍 상태 전이](results/transitions.png)

## 실행과 비용

2026-12-22 03:12:37 KST 재시작, 06:01:32 원격 단계 완료, 06:02:55까지 Stop 확인. 초기 API 호출 curl 56 뒤 EXITED를 확인하고 한 번 재시도했다. 서버 stopAt 10:52:36을 조회하고 원격 제한을 그보다 30분 이르게 적용했다. 네트워크 볼륨 전용 조회는 실패했지만 고정된 볼륨 ID와 /workspace 실제 마운트, 데이터와 원본 checkpoint SHA를 확인했다. RTX 4090, torch 2.5.1+cu121, Ultralytics 8.4.236. 8회 학습 로그 합 8600.69초. Pod 경과 약 2시간 50분, 시간당 $0.89로 GPU 약 $2.53. 선불 잔액 변화 약 $2.54로 개별 저장소 비용은 분리되지 않는다. 추가 결제·삭제 없음. 최종 API 상태 EXITED. [실측 지연시간](SPEED.md)은 같은 구조의 B2 가중치로 측정했다.

## 백업 및 재현

원격 /workspace/ai-model-g의 실험 파일 346개를 SHA로 검사했다. 중간 epoch 가중치와 훈련 이미지·그래프는 원격에 남겼고 로컬 outputs/g-backup에는 로그·상태 포함 292개를 해시 확인했다. 별도의 필수 목록 133개를 양측에서 대조했다. 8개 모델의 best/last 모두 로드해 800 CPU forward (1,5,13125)와 값의 유한성을 확인했다. 예측 14세트의 각 1124개 ID·좌표·점수 범위도 확인했다. [필수 검증](results/backup.json) · [가중치 해시](results/checkpoints.csv) · [시드별 지표](results/metrics.csv) · [평균과 SD](results/summary.csv) · [효과와 CI](results/paired.csv)

로컬 신뢰 백업이 있는 저장소 루트에서 다음을 실행한다. 원시 예측, 원본 데이터, 학습 로그와 가중치는 공개하지 않는다.

```sh
.venv/bin/python -m scripts.g_history
.venv/bin/python -m scripts.g_check
.venv/bin/python -m scripts.g_report
.venv/bin/python -m scripts.g_transitions
.venv/bin/python -m scripts.g_figures
.venv/bin/python -m pytest -q
```

실행 이력은 a2caea8 원격 기준, bf85ec4 확장, 38f8956 백업과 통계, a332ad7 자동 집계 Push 순이다. 중복 방지 파일을 유지한다. 종료된 Pod에서 재개하지 않는다. G3는 단일 후보를 한 번 선택했고 G4의 부정적 결과 뒤에 같은 Validation에 맞춘 재탐색을 하지 않았다.

다음 독립 검증은 고중첩 주행을 추가 확보하고, 이웃 방향을 반영하지 않는 회귀 대조와 기존 RepGT 및 다중 예측 방식을 비교한다. 한 대에서 두 대로의 회복과 반대 방향 손상을 함께 사전 지표로 정한다. 현 단계에서 성능 개선이나 KCI 신규성을 확정하지 않는다.
