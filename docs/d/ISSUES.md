# Experiment D 시작 시점의 이슈 감사

기준 커밋 57dbcfa. 기존 34건의 본문과 댓글을 확인하고 코드·보고서·로컬 산출물·커밋을 대조했다. 당시 Open 13건 중 12건은 증빙 댓글과 함께 종료하고 한 건은 진행 상태를 갱신했다. 기존 담당자와 본문이 일치하는 항목만 처리했다. 이후 생성된 D 이슈는 별도 관리한다.

## 기존 Open 항목

| 이슈 | 판정 | 검증 근거 |
|---|---|---|
| [#2](https://github.com/G-AILAB-oasisteam/ai-model/issues/2) | 완료 | 7017d78, 8da1fe0. src/ 패키지, requirements.txt의 torch 2.5.1 및 ultralytics 8.4.236, configs/dataset.yaml과 baseline.yaml, .gitignore 제외 규칙 및 로컬 .venv 확인. |
| [#3](https://github.com/G-AILAB-oasisteam/ai-model/issues/3) | 완료 | c9a4e60, 908dc87. scripts/prepare_dataset.py와 docs/b2/LEAKAGE.md 대조. KITTI 원본 7481개, Car 28742개, YOLO 라벨 일치. 기존 seed 42 분할 5236/1122/1123은 탐색용이다. |
| [#4](https://github.com/G-AILAB-oasisteam/ai-model/issues/4) | 완료 | 984315f, 4e513b9. scripts/analyze_dataset.py 및 dataset_statistics.csv에서 전체 51865개, Car 28742개, 이미지당 평균 3.842대와 중첩쌍 16539개 확인. docs/b2/comparison.csv에서 가림·절단·크기 구간 검증. 300 DPI 분포 그림도 확인. |
| [#5](https://github.com/G-AILAB-oasisteam/ai-model/issues/5) | 완료 | 975fa9f. scripts/run_baseline.py, src/analysis/pre_post_nms.py의 단일 forward와 COCO Car 2 매핑 확인. 로컬 inference_benchmark.csv에서 MPS FP32 640, 2.62408M, 6.6733 GFLOPs, 33.65ms 추론 및 메모리 기록 확인. |
| [#6](https://github.com/G-AILAB-oasisteam/ai-model/issues/6) | 완료 | e64867f. src/evaluation의 일대일 매칭, Ignore, AP101, 가림 및 쌍 평가 확인. A overall_metrics.csv와 overlap_metrics.csv에서 TP 3065, IoU ≥ .5 쌍 92개 확인. tests/test_evaluation.py 8개 통과. |
| [#7](https://github.com/G-AILAB-oasisteam/ai-model/issues/7) | 완료 | 461ba64, f45a92e. src/analysis/failure_analysis.py의 6종 우선순위와 merge_like 분리 확인. verification_report.md에서 classification 9개 포함 A 미탐 1102개 일치. 분류 규칙이 인과를 증명하지는 않는다. |
| [#8](https://github.com/G-AILAB-oasisteam/ai-model/issues/8) | 완료 | 7c2737d. scripts/evaluate_baseline.py 및 src/visualization, experiments/yolo11n_baseline의 baseline_report.md, 로컬 PNG·PDF 그래프와 qualitative/manifest.csv 확인. 정성 영상은 공개하지 않았다. |
| [#9](https://github.com/G-AILAB-oasisteam/ai-model/issues/9) | 완료 | 72348fc. .venv/bin/python -m pytest -q tests/test_evaluation.py 재실행 8개 통과. IoU, Ignore, 일대일, AP·PRF, 가림 그룹, overlap·merge를 확인했다. |
| [#11](https://github.com/G-AILAB-oasisteam/ai-model/issues/11) | 완료 | e57ea2a. README.md의 환경·절차·클래스 및 누수 한계와 experiments/yolo11n_baseline의 baseline_report.md·research_interpretation.md 문답 및 B 계획 확인. 실제 주행 중복은 후속 docs/b2/LEAKAGE.md를 참조한다. |
| [#12](https://github.com/G-AILAB-oasisteam/ai-model/issues/12) | 진행 중 | f45a92e. experiments/yolo11n_baseline/verification_report.md에서 GT 4167, TP 3065, FN 1102, classification 9건, 매핑·Ignore·ID·Wilson CI 확인. overlap_metrics.csv의 구간별 쌍은 8956/855/918/368/92개다. FP는 GT가 없어 레벨별 귀속 규칙이 필요하다. 타 레벨 Ignore AP 독립 대조, 6종 판정 경계 검산, A NMS IoU 변화 검토 및 전체 캐시 반복 대조가 남았다. 기존 결정성 확인 범위는 200장이다. 실제 주행 중복은 docs/b2/LEAKAGE.md 참조. |
| [#13](https://github.com/G-AILAB-oasisteam/ai-model/issues/13) | 완료 | 6019b5f. scripts/analyze_size_occlusion.py, size_occlusion_metrics.csv에서 height × occlusion별 GT·Recall·AP50 및 300 DPI 그림 확인. 크기 통제 후 비교로 인과는 추론하지 않는다. |
| [#14](https://github.com/G-AILAB-oasisteam/ai-model/issues/14) | 완료 | 67f636f. scripts/analyze_confidence_threshold.py, 로컬 predictions_val.pkl, threshold_prf_by_split.csv, threshold_occlusion_recall_by_split.csv와 그래프 확인. selected_threshold.yaml에서 Validation F1 0.7270, 임계값 0.35, Test 탐색 범위 표기 확인. |
| [#17](https://github.com/G-AILAB-oasisteam/ai-model/issues/17) | 완료 | 78c069c. docs/RUNPOD.md Step 1–6에서 clone·volume·업로드·smoke·calibration·본 학습·resume·patience 20·비용 산식·평가 절차 확인. 실행 결과는 docs/EXPERIMENT_B.md 참조. |

## 기존 Closed 항목

- #1은 #2~11로 분리된 상위 이슈다. 중복 개발 없이 기존 처리 유지.
- #10, #15, #16은 훈련 설정, CUDA 12.1 환경 및 A/B 비교를 확인했다. b10fcdc, dacec66, 7ebe355 및 6d8ab0d에서 구현과 실측을 대조하고 완료 체크리스트를 반영했다. B 결과 누락은 src/analysis/compare_experiments.py에서 처리한다.
- #18~20은 B 학습, 진단 및 통계 보고에 해당한다. docs/EXPERIMENT_B.md, experiments/comparison, ca977d3 및 6d8ab0d를 대조했다. 당시 이미지 단위 추정과 후속 주행 단위 추정을 구분한다.
- #21~26은 분할, 공식 평가, 대응 통계, 운영, 실측과 재감사다. 908dc87, bb9ec12, 0b8bb55, 08a2397, 22030f7, 963f6ec과 docs/b2 및 RESEARCH_STATUS.md를 대조했다.
- #27~34는 docs/c의 감사·Oracle·보정·특징·문헌·마스크·동일 FP 보고서와 1bea9a7, 4a45507, 1f81d68, 884d1b6, 44da61c, c6a473d, d740801, 11c95b2에 대응한다. 완료 체크리스트를 반영했다. 결과가 부정적이어도 검증 작업은 수행됐으므로 완료 상태를 유지한다. H1의 현 구현 확장과 H3의 인과 가설은 채택하지 않았다.
