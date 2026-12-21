# KITTI 연구 진행 기록

2026-12-21 03:27 KST 기준 experiment 브랜치, 기존 HEAD 78c069c. #18 학습, #19 진단, #20 통계. 기존 #7 #10 #12–17 참조.

- RTX 4090 확인. /workspace 네트워크 마운트 확인, 볼륨 이름은 미확인. /workspace/ai-model 아래 setup.log 및 data 전송 중. 로컬 전송 세션 44120, 설치 PID 704. 최초 tar 소유권 복원 실패 후 --no-same-owner 적용.
- Experiment A 원시 결과 검산 중. B 체크포인트 없음. 다음 단계는 manifest 대조, smoke, calibration, full, 동일 GPU 평가와 진단, 통계, 보고서 및 백업.
- PID 1 경과 약 0.54시간, 시간당 $0.90 가정 약 $0.49. 청구서 미확인. runpodctl API 키 없음. 연산 제한과 별개로 Pod 중지 필요.
- 원격 작업 폴더에서 bash scripts/research.sh 로 재개. state 및 logs 확인 후 재개하며 기존 deadline 유지. 최종 결과는 experiments 하위에 저장.

## 2026-12-21 03:41 KST

- #18–20, HEAD aa99c64 원격 확인. A 재검산 통과, 8 tests passed. A 재현율 0.7355, L2 0.4158. 동일 GPU A 재평가 별도 저장 예정.
- CUDA 12.1 ultralytics 8.4.236 설치 성공. 원격 driver PID 986, state/current transfer. 입력 manifest 14966행. 전송 완료 후 state/upload.ok 생성. 학습 전 체크포인트 없음.
- API v1 DNS 오류 후 v2 단일 Pod 조회로 SSH와 볼륨 매칭. GPU 시작 12/21 02:54:59 KST, $0.89/h, 약 $0.69 사용. logs/usage.log는 보수적으로 $0.90/h 적용. 서버 stopAt 12/22 22:14:59 KST 확인. 중지 테스트 없음. 40시간 작업 제한 및 직전 epoch 저장.

## 2026-12-21 03:49 KST

- 최신 코드 f476dc4. #15 완료, #18 #19 #20 진행. 모든 입력 해시 일치. A 원시 예측 검산 및 smoke 통과.
- 첫 보정 실패 원인은 resolve()로 YOLO labels 경로 유실. 분할 경로만 수정하고 ID 재대조 후 2차 보정 성공. 검증 mAP50–95 0.41922. 보정 82초(초기 준비 포함).
- 03:48:42 원본 가중치로 full 시작. 원격 worker 994. /workspace/ai-model/experiments/yolo11n_finetune/full/weights/last.pt 매 epoch 저장. 약 0.91h, $0.81.
- 로컬 백업 감시 bash PID 22225. 재시작 시 중복 실행 확인 후 source outputs/pod.env && caffeinate -i bash scripts/finish_research.sh 사용. outputs/backup-$RESEARCH_POD/verified와 평가 보고서를 검토하고 결과 커밋 및 원격 확인, #18–20 완료 후 reviewed 파일에 최종 커밋 해시 기록. 검증 성공 시 해당 Pod만 Stop. 서버 예약 별도 유지.

## 2026-12-21 04:08 KST

- HEAD 6a4864d. 65 epoch 완료, 검증 mAP50–95 0.76993. last.pt 및 epoch60.pt 확인. GPU 약 1.23시간, 추정 $1.10. 중간 백업 outputs/interim/weights/epoch20.pt SHA-256 일치.
- 이후 동일 GPU A/B 재평가, 진단, 통계 및 백업 자동 대기. 원격 logs/events 및 state/current가 최신 단계 기준.

## 2026-12-21 04:27 KST

- 실험 및 분석 완료. 결과 커밋 6d8ab0d. #10 #15 #16 #18 #19 #20 종료. 테스트 CUDA A/B 재현율 0.7351/0.9472, 차이 95% 구간 0.1978–0.2267. 상세 docs/EXPERIMENT_B.md.
- 100 epoch 완료. 배포용 best.pt와 last.pt는 experiments/yolo11n_finetune/full/weights에 보관. 중단 시 재개는 학습 중 저장한 optimizer 포함 epoch 체크포인트 사용. 종료 후 최종 가중치에는 optimizer가 없을 수 있음.
- outputs/backup-* 및 /workspace/ai-model에 raw prediction, 체크포인트, 진단 예시 5개, 로그 보관. inputs.sha256 14966개, results.sha256 270개 대조. 최초 집계 열 이름 오류 수정 후 원시 예측 재평가 일치. 별도 학습 시드 반복은 미실시.
- 현재 GPU 추정 1.54시간 $1.37. 학습과 평가 프로세스 종료. GitHub 최종 확인 후 자동 Stop 대기.

## 2026-12-21 04:27:41 KST 최종 확인

b28be93 원격 일치 및 백업 재검증 후 자동 Stop 성공. API 상태 EXITED 재확인. 실행 프로세스와 남은 실험 없음. 시작부터 상태 확인까지 약 1.545시간, 시간당 $0.89 기준 GPU 추정 $1.38 이내. stoppedAt 미제공으로 청구액은 미확정이며 저장소 비용은 별도. Pod와 볼륨을 삭제하지 않음. 재현 시 docs/EXPERIMENT_B.md와 결과 체크섬 참조.

## 2026-12-21 — A2/B2 준비 완료, 유료 실행 보류

- 기존 A/B와 검토 자료를 보존했다. 검토 474b22a, 수량 734fd8b, 동결 908dc87, 평가 bb9ec12, 통계 0b8bb55, 실행기 08a2397. 실행 시점의 전체 커밋은 git rev-parse HEAD 및 원격 state/source로 확인한다.
- 분할 seed 20261221, 학습 seed 42/123/2026. 영상 5240/1124/1117, 주행 99/21/21. 주행·이미지·해시 교집합 0. 주행 간 유사 테스트 영상 58장과 소형 L2 기여 주행 8개에 유의한다. configs/b2/SHA256SUMS와 docs/b2/LEAKAGE.md 참조.
- CPU 데이터 검증과 로더, 캐시 회귀 및 모의 장애 복구 시험 완료. 백업의 smoke_test.py가 중복 수집되던 문제는 pytest.ini로 tests에 한정했다. 28개 테스트 통과. 최초 후보의 소형 L2 단일 주행 편중을 동결 전 주행 기여 벌점으로 완화했다.
- #21–24 로컬 준비 범위 완료. #25 실제 A2/B2 대기. 실행 중인 B2 프로세스·체크포인트 없음. Pod 재기동과 API 호출 없음. 이번 GPU 비용 $0. 예상 2~3시간, 기존 요금 기준 $1.78~2.67.
- 향후 유료 실행 승인 및 기존 Pod 시작 후 저장소에서 caffeinate -i .venv/bin/python scripts/b2_launch.py --execute 로 실행·재개한다. 원격 /workspace/ai-model-b2/state/current, logs/events 및 experiments/b2/b{seed}/full/weights/last.pt를 확인한다. 백업 outputs/b2-backup. 중복 실행 방지와 종료 조건 및 미검증 범위는 EXPERIMENT_B2_PLAN.md 참조.

### #26 동결 후 재검증

원본 전체 재스캔 및 주행별·분할별 CSV와 JSON 독립 재계산 통과. 동결 체크섬 유지. 원시 예측이 체크섬 목록과 백업에서 동시에 누락되면 검사를 통과할 수 있던 문제를 필수 목록 대조로 수정했다. 오프라인 실행기, 셸 문법, 로컬 테스트 33개 통과. 실제 원격 백업·종료는 #25에서 검증할 예정이다. Pod 호출 및 추가 GPU 사용 없음.

## 2026-12-21 실제 A2/B2 완료 (#25)

실행 소스 963f6ec, 결과 22030f7. 기존 Pod와 볼륨 사용. 직접 SSH의 공개키 인증 거부 후 기존 RunPod SSH 프록시와 로컬 outputs/b2_proxy.py로 전송 계층만 대체했다. 원격 SSH 권한과 개인키 변경 없음. 프록시의 일시적 연결 장애 중에도 원격 작업은 계속됐다. 한국시간 14:57:15 시작, 20:57:15 서버 안전 종료 예약, 16:41:01 API EXITED 재확인. 확인 시점까지 약 1.73시간, 시간당 $0.89 기준 GPU 추정 약 $1.54. 재개할 작업 없음.

- /workspace/ai-model-b2/experiments/b2 및 outputs/b2-backup/experiments/b2에 원시 예측과 full/weights/{best,last}.pt 보관. results.sha256 323개 항목 검증. 결과표와 그림은 docs/b2/results/에 있다.
- Seed 42, 123, 2026 순서로 57, 71, 53 Epoch 완료. 최대 100, patience 20. 검증 최적 Epoch 37, 51, 33. 테스트 1,117장, Car 4,316개. 고정 confidence 0.25, NMS 0.7, TP IoU 0.5에서 B2 Recall 84.93 ± 0.38%, mAP50–95 62.65 ± 0.50%. A2 대비 Recall +8.82%p (주행 대응 부트스트랩 95% CI +4.93~+14.85%p). 주행 21개 중 Car 기여 15개. 유사 프레임 제외 시 +8.30%p. 클래스 구성과 학습의 효과가 섞여 있다.
- L2 Recall 65.46%, 높이 40px 미만 L2 50.64% (393개, 8주행). 세 시드의 미탐지 1,951건 중 저점수 1,045건, 후보 부족 469건, 위치 오류 211건, 매칭 경쟁 166건, NMS 60건. 같은 GT를 반복 관측한 수치다. 저점수 623건에서 IoU 0.7 이상 후보가 있었다. L2 할당 충돌군의 미탐률 차이는 크기 통제 후 세 시드 모두 음수로 바뀌어 인과 주장 근거가 부족하다.
- 검증 FP 예산으로 정한 임계값에서 테스트 FP/image는 A2 0.449, B2 0.516/0.484/0.552였다. A2와 B2의 동일 오탐 조건이 성립하지 않아 동일 오탐 개선 주장은 보류한다. 기존 B와의 차이도 누수 효과로 단정할 수 없다.

## Experiment C 로컬 분석 (#27–32)

기준 34a77b1과 원격 일치. B2 백업 323개와 실패 관측 1,951건 재검증 완료. #27 재현 기록은 docs/c/AUDIT.md에 있다. #28–32는 Validation 기반 분석·검증 단계다. GitHub Secret Scanning 비활성 확인 후 scripts/c_scan.py --history로 로컬 서명 검사를 수행했다. RunPod 접근 및 GPU 비용 없음.

### Experiment C CPU 결과 확정

- 감사 1bea9a7 (#27), 특징 884d1b6 (#30), 문헌 44da61c (#31), Oracle 4a45507 (#28), 재채점 1f81d68 (#29), 경계 가설과 실행 c6a473d (#32). 최신 기록은 git log -1로 확인한다. 공개 범위와 재현 지침은 EXPERIMENT_C_PLAN.md에 있다.
- Validation의 Post Oracle Recall 상한 90.69%. Isotonic은 ECE를 개선했으나 AP가 하락했고 TP×IoU 전이 Small L2는 −2.08%p였다. C3 방향 항의 Small L2 추가 이득 0. H1 확장 중단, H3 보류. H2 F1−F2 우선 검증 제안, F3 면적 마스크는 Train 20,041개 적용 완료. 효과 미확정.
- docs/c/seed_summary.csv, paired_val.csv, direction.csv, boundary.csv 참조. CPU 재현본 outputs/c-run.HuHYYxeR에서 감사 JSON 및 15개 CSV가 시간 열 제외 허용오차 내 일치했다. 전체 45개, 격리 C 시험 12개 통과. 실행 중 셸 파일에 요약 단계를 추가해 기존 프로세스가 경계 집계 직후 구문 오류로 종료됐다. 요약·시험·비교를 해당 디렉터리에서 이어 실행했다. 재발 방지를 위해 전체 명령 블록을 시작 전에 파싱하고 HEAD를 고정하도록 수정했다. 최종 스크립트는 bash -n과 --verify로 확인했다.
- 로컬 이력과 단계별 변경 파일의 제한된 서명 검사에서 탐지 0건. GitHub Secret Scanning 비활성. 자동 승인 검토에서 일괄 이슈 변경이 거절돼 번호와 제목을 재조회하고 C 이슈만 명시해 기록했다. 기존 B2 자료는 그대로다.
- 이번 단계 GPU 0시간, 비용 $0. 실행 중 학습 없음. CPU 재현은 bash scripts/c_run.sh 로 시작한다. 다음 유료 실험은 승인 후 F1/F2 6회, 약 2.5~4시간($2.23~3.56) 예상. C Test 평가, 외부 검증, GPU/NPU 성능 측정은 아직 하지 않았다.

### Experiment C 후속 검증 #33, #34

기준 a89381f에서 B2 로컬 백업 323개 해시 재확인. #33 d740801의 docs/c/EQUAL_FP.md에 Validation 899 FP에서 TP×IoU의 Small L2 변화 −2.08%p, GT IoU Oracle +19.17%p를 기록했다. #34 11c95b2의 docs/c/MASKS.md에 Train 경계 단독 1726개, 중첩 제거 결합 1610개 유효 GT를 기록했다. H1 현재 방식은 확장하지 않고 H3는 계속 보류한다. H2의 F1/F2 비교를 먼저 수행하고, F3에는 공통 표본 대조를 추가한다.

신규 두 분석을 격리 재실행해 CSV 3개 재현. 기존 재현본 포함 CSV 18개, 감사 JSON 대조 통과. 전체 테스트 49개 통과, sklearn iprint 경고 3회. 재실행은 bash scripts/c_run.sh, 해시 검증은 --verify 옵션 사용. 실행기 통합 후 전체 장시간 분석은 반복하지 않았다. 마지막 기록 커밋은 git log -1 -- RESEARCH_STATUS.md로 확인한다. 새 Test 평가·GPU 학습·RunPod 접근 없음. 현재 GPU 비용 $0, 다음 F1/F2 6회 추정 2.5~4시간, $2.23~3.56.

## Experiment D 실행 중 (#35–37)

사전 조건 a354f69, 학습·평가 소스 a4bd97c. 기존 4090과 볼륨 재사용, 선불 잔액 및 $0.89/h 확인. 첫 start 요청 실패 후 EXITED와 기존 시작 시각을 재검증하고 재시도했다. 2026-12-21 12:41:32 UTC 시작, 서버 18:41:32 UTC Stop 예약 확인. GPU 6시간 상한 약 $5.34. B2 세 checkpoint와 데이터 해시 및 CUDA 환경 통과. 기존 34개 이슈 검토 결과 docs/d/ISSUES.md. 13건 중 12개 완료, #12 미완료.

로컬 outputs/d-live.log와 원격 /workspace/ai-model-d/state/current 및 logs/events 기록. 중단 시 같은 실행의 outputs/d-source를 유지하고 Pod가 RUNNING일 때만 caffeinate -i .venv/bin/python scripts/d_launch.py --resume 사용. state/*.ok와 experiments/d/f*/weights/last.pt로 재개한다. outputs/d-backup에 백업 대조 후 공개용 표·그래프만 게시하고 Stop한다. 원격 제어는 기존 SSH 프록시를 썼으며 재현용 스크립트에는 접속 식별자를 저장하지 않았다.

### D 유료 실행 종료 및 사후 검증 (#36)

6개 훈련 완료. F1 완료 Epoch 83/69/83, F2 72/76/44. KITTI에서 경계로 잘린 면적 0 박스로 중단돼 평가 전용 1329a30을 적용하고 완료 단계부터 복구했다. 학습 재개 경로 9f77db8은 재학습 없이 로컬 테스트했다. 결과 a0f95b4. 원격·로컬 해시 243개 대조, 로컬 KITTI 9개 재생 및 표 6개 일치. Stop 후 2026-12-22 00:17:46 KST에 EXITED 재확인. 약 2.60시간, GPU 추정 $2.32. 청구 조회 마지막 구간은 미확정. 추가 결제 없음.

docs/d/REPORT.md에서 F1−F2 Small L2 +1.50%p, F1−B2 −1.33%p. 채택 보류. 유료 프로세스와 재개할 훈련 없음. #37 교사 적합성 분석은 CPU로만 수행한다. 기존 이슈 감사 후 #12는 미완료로 유지했다.

### D 및 F3 준비 종료

감사 81b6da4, F3 구현 0e7821a, 교사 검증 docs/d/F3.md 및 teacher.csv. F1 단독 TP 96건, B2 단독 112건. 빈 마스크 38/400개에서 F1 Recall 13.16%. F1 교사 채택은 보류한다. 63개 테스트 통과, 기존 SciPy 옵션 경고 3건. GPU 종료와 로컬 백업 검증 완료. F3 재현은 .venv/bin/python scripts/d_teacher.py, 원격 지표 검산은 .venv/bin/python scripts/d_replay.py. 최신 반영은 git log -1 -- RESEARCH_STATUS.md로 조회한다. 별도 승인 전 추가 GPU 사용 계획 없음. 다음 연구는 독립적인 고해상도 교사 검증과 훈련 전용 분기 대조다. 미완료 #12의 내용은 docs/d/ISSUES.md에 있다.

## Experiment E (#38)
B2 Validation 3 seed × 3 해상도 CPU 추론 진행. docs/e/PLAN.md 기준. GPU 미사용.

E CPU 9/9 및 통계 완료. 6186bc1, dae761a와 docs/e/REPORT.md 참조. #38 GPU 실측 대기, 추가 비용 $0. 960 FPPI 초과, 800 후속 검증 후보. #12 유지. 재개 시 shasum -a 256 -c docs/e/cache.sha256 실행.

## Experiment F (#39) 로컬 검증 종료

217668f, 6b60c34 및 후속 결과는 docs/f/REPORT.md와 docs/f/PLAN.md에 기록했다. 동일 FP 899건에서 Small L2 +4.33%p, Pair +3.25%p. 고정된 같은 Pair의 P3 분리도는 감소해 해당 증류 기전은 보류한다. 다음은 위치 분포 검증이다. 로컬 테스트 14건 통과. GPU 0시간, $0. #12와 #38은 계속 열어 둔다. 후속 유료 측정은 별도 승인 필요.

## Experiment G 진행 (#40, #41)

기준 79e426f, G0 실행 a2caea8, G2 확장 bf85ec4, A 감사 eff866b. 사전 기준은 EXPERIMENT_G_PLAN.md. Pod 재시작 후 서버 자동 Stop 2026-12-22 10:52:36 KST 확인. 작업 마감 30분 전. 0.89 USD/h. 원격 /workspace/ai-model-g, 로컬 outputs/g/controller.log. 기존 세션 단절 시 먼저 API 상태와 outputs/g/lock 확인 후 실행 중인 Pod에만 caffeinate -i python3 -u -m scripts.g_launch --resume 사용. 새로 시작하지 않는다. G0 800 실제 학습 중, 이후 15 epoch 대조와 회귀 손실, 조건부 대체안과 G4. 신규 모델 Test 미사용. 로컬 테스트 86개 통과. #12 독립 검증 종료.

G0 seed 42는 61 epoch 완료. #38 GPU 측정 9건 확인, 7a4bea5로 종료. G1의 탐색 A에서 Pair 단일 87/193, 중첩 GT 경쟁 31건. 다음은 사전 정의된 동일 학습량 회귀 방향 실험이다.

G0 세 seed 61/53/72 epoch 완료. 15 epoch seed 42 control 대비 pair A에서 Pair +3.11%p, L2 +2.01%p, mAP −0.61%p, FPPI −0.006. 기존 탐색 기준 통과로 G4 시작. G5는 미실행. 정식 기준은 그대로 적용한다.

## Experiment G 종료

a332ad7 자동 결과 Push 후 Stop 및 EXITED 재조회 완료. 총 8회 학습, 약 2시간 50분, GPU 약 $2.53. 원격 /workspace/ai-model-g, 로컬 outputs/g-backup. 필수 133개 및 전송 292개 SHA 일치, best/last 16개 CPU forward 통과. #40/#41의 결과는 docs/g/REPORT.md 및 docs/g/results. G4 고정 Pair +1.12%p, L2 +1.49%p이나 C와 seed·주행 민감도 기준 미달로 미채택. 재시작 금지. 다음 과제는 독립 고중첩 구간 확보와 1→2 및 2→1 동시 분석. 재현 절차는 보고서 참조. 마지막 변경은 git log -1 -- docs/g로 확인한다.
