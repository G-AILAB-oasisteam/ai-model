# 중첩 차량의 회귀 간섭 가설

실제 YOLO11n은 C3k2, SPPF, C2PSA를 포함한 0~10 Backbone에서 추출한 정보를 11~22 Neck에서 융합하고 16/19/22의 stride 8/16/32 출력을 Detect 23에 전달한다. 800 기준 100², 50², 25²의 13,125개 위치다. 분류 BCE와 TAL 할당, CIoU, DFL을 유지한다. G는 학습 criterion의 regression 항만 바꾼다.

GT g의 다른 GT 중 IoU가 가장 큰 h를 정한다. 변환된 Train box 기준 IoU ≥0.30이고 g에 TAL로 할당된 positive만 쓴다. 좌표는 xyxy, S=(w,g높이,w,g높이), e=(decode(DFL)−g)/S, d=(h−g)/S다. 각 변의 오차가 이웃 방향으로 함께 움직이는 현상이 한 대만 검출되는 원인 중 하나라면 다음 항이 Pair Recall을 개선할 수 있다.

- pair 항은 min(2, max(0, e·d / max(0.05, ‖d‖₂)))이다. 정답일 때와 이웃 반대 방향일 때 추가 벌점은 없다. 실제 중첩 자체를 없애는 목적은 없다. 이웃과 직교하는 오차는 원래 회귀 손실에 맡긴다.
- direct 대체안은 min(2, ‖e‖₁/4)이다. 방향과 무관하게 같은 positive를 재가중한다. 후보와 loss scale이 같다고 가정하지 않는다.
- 각 항은 유효 positive 평균에 0.5를 곱해 box loss에 더한다. 분모 하한은 1이다. 배치 크기 배율은 기존 방식이다. 두 후보 모두 추론 그래프와 전체 Fine-tuning 정책을 유지한다.

학습 전에 G1의 A에서 한 대만 탐지되는 사례가 있는지 검사한다. 이 검사는 적용 대상의 존재만 확인하며 간섭의 인과적 증거는 아니다. 경쟁·위치보다 점수 부족이 지배하면 단독 회귀 보정의 효과가 제한될 수 있다. 이웃이 많은 GT에서 최대 한 이웃만 반영하고 라벨 없는 가림이나 positive가 전혀 없는 GT에는 직접 작용하지 않는다.

대조는 동일 15 epoch schedule, 42 seed, 같은 COCO 초기화다. 15 epoch의 800 control과 통과 후보만 비교하고 장기 baseline에 대한 단기 성능 차이는 채택 근거로 쓰지 않는다. D와 F에서 BatchNorm 및 gradient를 검증한 Freeze는 이번에 사용하지 않는다. Freeze를 재도입하면 각 정책의 무손실 대조를 동일하게 추가한다.

P2 직접 검출은 stride 4에 200² 위치를 추가하는 구조로 D의 P2→P3 융합과 다르다. 해상도 효과와 겹침 효과 분리를 위해 보류한다. 변형 attention, context, C3k2 변경, adapter 및 동적 특징 융합은 각각 샘플 위치·수용영역·용량이 바뀌므로 추가 matched control이 필요하다. F의 측정에서 P3 분리 증가가 없었고 C의 점수 보정과 할당 인과 가설도 미지지여서 우선순위를 낮췄다. Localization Distillation은 향후 교사 위치 분포 우위 검증 뒤 비교한다. 15 epoch당 약 5~10분, $0.07~0.15로 계획하고 실제 비용은 Pod 시간으로 보고한다.
