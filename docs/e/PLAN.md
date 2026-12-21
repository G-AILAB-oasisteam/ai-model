# Experiment E 사전 규약 (#38)

D의 F1/F2는 미채택, F1 Teacher 보류. B2의 640 학습 best.pt 세 개를 각각 FP32 CPU로 square letterbox 640/800/960 추론한다. Test와 학습은 제외한다. D의 Custom AP와 matching, NMS 0.7, floor 0.01, Car Pair IoU ≥0.3 양쪽 검출을 유지한다. 원본 높이 h 기준 L2를 h<25와 25≤h<40으로 구분한다.

Validation 21개 drive를 이름순 0부터 번호 매겨 이미지 및 Small L2 수만으로 3개 그룹을 고정한다. A는 5,8,3,9,11,13,19, B는 7,2,12,14,15,17, C는 나머지다. 각 그룹이 평가일 때 다음 그룹에서 seed·해상도별 FPPI ≤0.8 내 TP 최대인 가장 높은 threshold를 구하고 마지막 그룹에서 Small L2 Recall의 seed 평균이 가장 높은 후보를 선택한다. 동률이면 작은 해상도를 택한다. 평가 그룹에서 재조정하지 않는다. 선택 정책과 고정 후보별 out-of-fold 결과를 분리한다.

640 대비 Small L2 +2%p, mAP 손실 ≤0.5%p, 실제 FPPI 차이 ≤0.02, 한 drive씩 제외해도 양의 차이를 Teacher 추가 검토 기준으로 삼는다. 단일 seed 의존 여부도 보고한다. Teacher 추론 비용은 별도 판단한다. 3 seed 표본 SD와 고정된 out-of-fold 예측에 대한 paired drive bootstrap 10,000회 percentile 95% CI를 사용한다. threshold 추정과 학습 변동까지 포괄하지 않는다. 기존 Validation은 checkpoint 선택에 쓰여 독립 외부 검증은 남는다.
