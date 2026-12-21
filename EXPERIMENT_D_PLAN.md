# Experiment D — 사전 동결

C의 최종 후속 커밋 57dbcfa. #35 전체 모델, #36 실험, #37 교사 판단. H1은 확장 중단, H3 보류. 동일 학습 Seed 42/123/2026 각각 F1과 F2를 순차 실행한다. 동일 B2 Train 5240장과 Validation 1124장, configs/b2/train.yaml 및 Ultralytics 8.4.236을 적용한다. B2 Test는 이미 탐색에 사용했고 이번 모델 선정에서는 열지 않는다. 분할 보존용 전체 파일 무결성 감사만 허용한다.

단일 Car로 COCO 가중치를 먼저 이식한 뒤 layer 16의 P3에 잔차를 더한다. F1은 layer 2의 P2에서 DW 3×3 stride 2, F2는 기존 P3에서 stride 1. 동일 PW 1×1 영 초기화로 원래 출력을 유지한다. 공통 시드에서 파라미터별 초기값과 전체 초기 출력의 일치, 역전파를 검증했다. docs/d/architecture.json의 Conv FLOPs는 각 출력 원소별 MAC×2, gflops는 Ultralytics 추정으로 attention 연산 전체의 물리적 비용을 보장하지 않는다.

Validation best로 각 모델을 평가한다. B2의 원본 checkpoint를 같은 GPU에서 재측정한다. 첫 운영점은 같은 Validation에서 FP ≤899(0.8/장)인 임계값 중 TP 최대, 동점은 높은 점수 우선. 실제 FPPI 및 .25 병기. 주행 쌍별 10,000회 percentile bootstrap과 주행 하나씩 제외한 차이를 계산한다. Validation에서 checkpoint·운영점을 선택한 탐색 결과다. Test 재선정 금지. 고정 640, batch 1 FP32, GPU에서 미리 준비한 입력으로 전체 모델 forward를 동기화해 50회 예열 후 500회 평균, NMS·입출력 제외. Peak allocated MiB는 추론 측정이다.

일차 F1−F2 및 추가 F1−B2 각각 세 Seed 평균 Small L2 +2%p 이상, mAP 손실 0.5%p 이내, 지연 증가 5% 이내, FPPI 절대 차이 0.02 이내, 모든 주행 제외 차이 양수를 동시에 요구한다. CI 하한 양수 여부는 따로 기록한다. 별도 미사용 외부 검증은 C의 BDD100K 독립 영상 계획을 유지한다. 배포 성능과 가림 라벨 호환성 검증 전 일반화 주장을 유보한다.
