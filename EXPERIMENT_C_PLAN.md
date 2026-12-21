# Experiment C — 가림 차량 미탐 개선 연구

2026-12-21. B2 동결본 34a77b1 이후의 독립 CPU 연구다. 원본 Test는 B2 감사에만 재사용했다. C의 결과는 Validation 탐색이며 학술지 투고용 확증 결과로 인용하지 않는다.

1. [재현 감사와 H3](docs/c/AUDIT.md), [점수와 위치](docs/c/CONFIDENCE_ANALYSIS.md), [Oracle](docs/c/ORACLE_ANALYSIS.md)
2. [Calibration](docs/c/CALIBRATION_RESULTS.md), [품질 표적과 검증 주행 전이](docs/c/RANKING.md), [DFL 재추론](docs/c/LOCALIZATION_UNCERTAINTY.md)
3. [특징 구조](docs/c/FEATURE_ARCHITECTURE_REVIEW.md), [문헌](docs/c/RELATED_WORK.md), [신규성](docs/c/NOVELTY_ANALYSIS.md)
4. [경계 지도 제안과 Train 실측](docs/c/RESEARCH_HYPOTHESES.md), [실험 설계](docs/c/ABLATION_PLAN.md)

## 판단과 비용

C0는 확률 보정 대조로만 유지한다. C1과 C3는 작은 L2에서 재현율 이득이 없어 확장 중단, H3 보류. F1과 F2의 동일 연산량 비교가 다음 단계다. F3는 그 비교를 통과한 뒤 검증할 훈련 전용 증류 가설이다. 개선 학습을 실행하지 않았다.

이전 B2 로그상 학습 시간 974+1292+946초로 3개 seed당 약 0.89시간이다. F1/F2 각각 3회, 기존과 비슷한 조기 종료 가정에 평가와 I/O 여유를 포함해 2.5~4시간, 기존 $0.89/h에서 약 $2.23~3.56로 계획한다. 6회 모두 100 epoch까지 진행하면 18초/epoch 기준 학습만 3시간이다. 환경·수렴 속도에 따라 초과할 수 있다. F0 및 F3는 이 예산에서 제외한다. 현재 사용량은 GPU 0시간, $0이다.

## 재현과 공개 범위

저장소 루트에서 bash scripts/c_run.sh --verify 로 게시물 해시를 대조한다. bash scripts/c_run.sh 는 현재 HEAD에서 별도 outputs/c-run.* 디렉터리를 만들어 분석과 C 테스트를 실행한다. 신뢰할 수 있는 로컬 B2 백업과 data 경로가 필요하다. 원본 산출물을 덮어쓰지 않는다. 실패 단계는 current와 단계별 log에서 확인하고 해당 작업 디렉터리에서 원본 .venv의 Python으로 scripts/c_단계명.py를 재실행한다. CPU 시간과 그림의 메타데이터는 재실행마다 달라진다.

로컬 Python 3.12, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.4.2, torch 2.5.1, torchvision 0.20.1, Ultralytics 8.4.236, Matplotlib 3.11.2를 사용했다. sklearn의 L-BFGS가 SciPy의 지원되지 않는 출력 옵션 iprint를 전달해 경고가 있었고 수렴 실패 경고는 없었다. 분석 코드에서 pandas의 gt 메서드와 동일한 열 이름 충돌은 키 접근으로 수정하고 재산출했다.

[KITTI 공식 안내](https://www.cvlibs.net/datasets/kitti/)에 따라 Andreas Geiger, Philip Lenz, Raquel Urtasun 등 KITTI 저작진의 CC BY-NC-SA 3.0 조건을 준수한다. 원본 접근은 별도로 취득해야 한다. 기업의 별도 공개 규정 및 상업적 사용 권한은 확인되지 않았다. 사용자 승인 범위의 자체 연구 코드와 문서·집계만 공개한다. 제3자 원문과 외부 구현, KITTI 영상·라벨, 원시 예측·가중치를 포함하지 않는다. 로컬 Git 서명 검사는 모든 비밀을 탐지한다는 보장이 없다.

[Seed 요약](docs/c/seed_summary.csv)은 순위 실험과 DFL 실험의 Seed별 지표에서 표본 표준편차를 계산한다. scripts/c_compare.py --compare 실행경로 검사는 감사 JSON과 CSV 전체를 비교한다. 세 시간 측정 열만 제외하고 rtol 1e-7, atol 1e-9를 적용한다.

## 후속 검증

- [동일 오탐 분석](docs/c/EQUAL_FP.md)은 fold별 허용 FP 수를 모두 소진하도록 원점수로 동점을 해소했다. 실제 임계값을 다른 주행에 옮기는 분석은 별도다.
- [경계 영역 대조](docs/c/MASKS.md)는 중첩 제거에 따른 보조 지도 표본 선택을 측정했다. F3는 조건부 제안으로 유지하며, 결합안을 단독 기본값으로 채택하지 않는다.
- scripts/c_run.sh에서 equal 및 masks 단계를 추가했다. scripts/c_equal.py와 scripts/c_masks.py의 개별 재현도 가능하다.
