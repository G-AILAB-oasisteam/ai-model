# Experiment F 연구 규약과 재현 절차

[Issue 39](https://github.com/G-AILAB-oasisteam/ai-model/issues/39) 범위는 로컬 기전 검증이다. E의 결과를 본 뒤 정의한 탐색 연구다. B2의 각 640 학습 가중치를 복제한 800 입력 Teacher와 640 Student를 비교한다. 새로운 800 학습은 없다.

## 반증 기준과 신규성

가설은 겹치는 두 Car의 P3에서 Teacher가 더 잘 분리하는 경우에만 관계 증류를 추가하면, 단순 Foreground 증류보다 Small L2와 Pair 동시 탐지가 모두 개선된다는 것이다. 첫 단계에서 교사 분리도 자체가 높지 않으면 해당 기전을 보류한다. 분리도는 소유 셀에서 면적 가중 평균한 채널 벡터 간 cosine distance로 정의한다. 탐색 분석은 양의 교집합이 있는 다른 차량 중 최소 거리를 비교한다. 가장 유사한 이웃이 해상도에 따라 달라질 수 있다. 성능 평가의 Pair 정의는 GT IoU ≥0.3으로 더 엄격하다.

후속 실험에서는 동일 Pair에 한정해 Student 거리보다 큰 Teacher 거리까지의 부족분만 제곱하고, 원래 detection loss는 모든 GT에 유지한다. Teacher와 Student의 마스크가 비면 해당 항만 제외하고 제외율을 측정한다. 유효 위치가 없는 GT에는 비독점 ROI pooling을 별도 대조한다. GT 기반 선택은 학습 전용이다. GT box 경계는 실제 가시성 라벨이 아니다.

- [FGD, Yang 등](https://arxiv.org/abs/2111.11837)은 위치·채널의 중요도와 전역 관계를 다룬다. 본 Global/Foreground cosine은 단순 대조군이다.
- [GID, Dai 등](https://openaccess.thecvf.com/content/CVPR2021/papers/Dai_General_Instance_Distillation_for_Object_Detection_CVPR_2021_paper.pdf)은 인스턴스 및 관계 증류를 이미 제안했다. 관계 항 자체는 신규성이 없다.
- [Localization Distillation, Zheng 등](https://arxiv.org/abs/2102.12252)의 경계 분포 전달은 P3 증류와 다르며 localization 개선의 경쟁 설명이다.
- [Repulsion Loss, Wang 등](https://arxiv.org/abs/1711.07752)은 군중의 인접 박스 간섭을 회귀 단계에서 억제한다. 차량 특징 거리로의 전이는 검증이 필요하다.
- [YOLOv9, Wang 등](https://arxiv.org/abs/2402.13616)의 PGI처럼 학습용 보조 감독은 선행 사례가 있다. Teacher 없는 에너지 감독으로 추가 신호 자체를 통제한다.

고해상도, 부분 Freeze, 마스크 결합만으로 최초성을 주장하지 않는다. 교사 거리 우위에 조건을 둔 단방향 항의 증분 효과와 제외 편향 완화가 검증되어야 한다. 현재 해당 항은 가설이며 구현한 대조 손실과 구별한다.

## 학습 전 검증 및 향후 비교

Backbone 0~10은 Conv/C3k2의 단계별 다운샘플링과 SPPF·C2PSA, Neck 11~22는 양방향 융합, Detect 23은 노드 16/19/22의 P3/P4/P5를 받는다. Student stride 8 P3는 80×80, Teacher는 100×100이다. 실제 반올림한 가로·세로 크기와 좌상단 정수 패딩으로 셀 중심을 원본 좌표로 되돌린 뒤 Teacher 좌표로 보내 bilinear sampling한다. 셀의 명목상 대응만 보장하며 receptive field의 동일성을 보장하지 않는다.

Freeze 없음, 0~4, 5~10, 0~10 각각에서 동일 초기화와 학습량으로 보조 항 off 및 Foreground on을 비교한다. 학습 전환마다 configure를 호출해 고정층 BN을 eval로 되돌린다. 후반만 고정할 때 초기층 gradient 경로는 남긴다. DFL 고정 투영은 항상 동결한다. Teacher는 eval·detach한다. 파라미터 추가 없이 학습 시에만 hook으로 P3를 얻는다. 검증에서 Student 단독 추론과 실제 export 동등성 검사를 별도로 실시한다.

추가 대조는 Global, 전체 Car Foreground, 원본 h<40 가중치 2, Small L2 가중치 2, 모든 경계, 선택 경계, 동일 면적 Random, Teacher 없는 P3 에너지 BCE다. Train에서만 loss 계수를 정하고 동일 gradient 규모를 맞춘 비교를 추가한다. 실제 증강에는 동일 원본의 geometric transform을 양쪽에 공유하고 GT 순서·ignore·원래 높이·occlusion을 보존하는 배치 연동이 선행되어야 한다.

B2 Frozen Split, 42/123/2026을 유지한다. E의 주행 분리 calibration·선택·평가를 고정하고 실제 FPPI와 별도 FROC를 병기한다. 같은 Freeze의 off 대비 Small L2 +2%p 이상, Pair 양의 변화, FPPI 차이 ≤0.02, mAP 손실 ≤0.5%p, 한 drive 제외 시 개선 방향 유지를 요구한다. 두 주 지표는 paired drive bootstrap과 Holm 보정, seed별 효과와 평균±SD를 별도 보고한다. Precision, Recall, F1, AP50/75, mAP50–95, KITTI Car AP_R40, L2, Tiny L2, Parameters, FLOPs, GPU latency, peak VRAM도 기록한다. 기존 Test는 탐색에 쓰였으므로 선택에 사용하지 않는다. 독립 외부 후보 BDD100K는 가림 라벨 호환성·사용 조건과 영상 중복을 먼저 확인하고 KITTI L2와 직접 합치지 않는다.

## 재현

신뢰하는 원본 로컬 백업과 프로젝트 가상환경을 사용한다. 저장소 루트에서 실행한다.

```sh
mkdir -p outputs/f
shasum -a 256 -c docs/e/cache.sha256 docs/e/results.sha256
.venv/bin/python -m scripts.f_compare
.venv/bin/python -m scripts.f_features
.venv/bin/python -m scripts.f_pairs
.venv/bin/python -m scripts.f_summary
.venv/bin/python -m scripts.f_coverage
.venv/bin/python -m scripts.f_probe
.venv/bin/python -m pytest -q tests/test_f.py tests/test_e.py tests/test_d_distill.py
```

다음 유료 단계는 #38 측정이다. 승인 후 동일한 백업 경로와 가상환경이 준비된 CUDA 호스트에서 `.venv/bin/python -m scripts.e_gpu`를 실행한다. 이 명령은 Pod 시작·종료나 비용 제한을 수행하지 않는다. 실행 전 요금과 별도 자동 종료 확인이 필요하다. 이전 $0.89/h 가정에서 준비 포함 10~20분이면 약 $0.15~0.30이다. D의 모델당 약 20초/epoch를 참조해 4정책 × 2손실 × 3seed × 20epoch, 절반의 실행에 Teacher로 1.5~2배 시간이 든다고 가정하면 학습만 약 3.3~4시간, $2.97~3.56이다. 평가·준비 비용과 실제 처리량은 별도이며 기존 승인을 이월하지 않는다.
