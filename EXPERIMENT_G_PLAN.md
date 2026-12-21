# Experiment G 사전 규약 (#40, #41)

A~F와 B2 split을 보존한다. 이전 Test는 탐색에 노출됐고 여기서는 읽어 평가하지 않는다. Validation의 E 그룹 A는 탐색 선택, B는 threshold 보정, C는 최종 내부 점검에 사용한다. checkpoint 선택에는 기존 B2와 동일한 전체 Validation fitness를 써 C도 독립 표본은 아니다. 전체 Validation은 기술통계다.

G0는 COCO YOLO11n에서 B2 train.yaml 중 입력만 800으로 변경한다. 초기 seed 42 후 123, 2026을 진행한다. B2 640학습의 640/800 추론을 분리한다. 960은 E의 FPPI 증가로 속도만 측정한다. 이번에는 용량 변화보다 회귀 간섭 원인을 우선하여 s/m을 제외한다.

G1은 42 기준 모델의 A에서 GT IoU ≥0.30인 차량 쌍 중 하나만 탐지된 비율과 오류를 집계한다. G2는 이러한 쌍이 있으면 실제 겹침을 보존하는 회귀 대조를 우선한다. 각 GT에 할당된 positive의 예측에서 정답 이웃과의 상대 좌표 또는 이웃 침범 오차를 억제한다. 실제 GT와 일치하면 추가 손실은 0이어야 한다. 대체안은 중첩 GT에 할당된 positive의 직접 좌표 오차 재가중이다. 모든 arm은 동일한 전체 fine-tuning이다.

G3는 42, 15 epoch, 동일 초기화와 schedule의 control과 첫 후보 각 1회. B에서 FPPI ≤0.8로 TP 최대인 최고 threshold를 고정한다. A에서 Pair +1%p 이상, L2 비감소, mAP 손실 ≤1%p, FPPI 증가 ≤0.05이면 통과. 실패하면 대체안 1회만 같은 대조군과 비교한다. 둘 다 실패하면 G4 생략. 탐색 통과 시 G4는 최대 100 epoch patience 20, 세 seed에서 G0와 비교하며 조기 종료 및 시간 제한을 적용한다. 성공을 위한 재탐색은 금지한다.

채택 조건은 전체 Validation의 B 고정 threshold 기준 Pair +2%p, L2 +1%p, Small L2 양의 변화, mAP 손실 ≤0.5%p, 절대 FPPI 차이 ≤0.02, C에서도 두 주지표 양의 변화, seed 및 drive 하나씩 제외 시 두 개선 방향 유지다. latency 상한은 없다. 효과량은 절대 차이, paired drive bootstrap 10000회 95% CI, seed×drive 민감도와 두 주지표 Holm 보정 결과를 병기한다. 고정 FP 899 사후 FROC는 배포 threshold와 구분한다. 독립 외부 검증 전 일반화는 보류한다.

기존 Pod에 한정한다. 추가 비용 $15와 8시간 중 이른 한도보다 보수적으로 최대 7시간 40분, GPU 비용 $12 이하, 백업 및 종료 여유 30분을 둔다. 서버 stopAt 확인 이전 학습 금지. 실패한 실험도 보존한다.
