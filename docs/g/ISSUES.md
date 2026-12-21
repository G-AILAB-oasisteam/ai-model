# Issue 감사

시작 시 gh issue list --state all로 #1~39의 상태·본문·댓글을 조회했다. 기존 [D 감사](../d/ISSUES.md)의 근거와 이번 원시 캐시 및 테스트를 재사용했다. 기존 완료 항목을 다시 닫거나 다른 담당자의 기록을 수정하지 않았다.

|범위|대조 자료와 조치|
|---|---|
|#1~11, #13~17|기존 D의 A 검증 기록, scripts/run_baseline.py, scripts/evaluate_baseline.py, experiments/yolo11n_baseline 및 테스트. 기존 종결 유지.|
|#12|[전체 캐시 두 번 재검산](AUDIT_A.md), eff866b. 한계와 결과를 남기고 완료 처리.|
|#18~26|B2 split, configs/b2/SHA256SUMS, docs/b2/results, scripts/g_history.py와 323개 백업 검증. 실험 B는 주행 누수가 있는 탐색 결과로 보존.|
|#27~34|docs/c/audit.json을 임시 디렉터리에서 재생하고 D의 판단 기록과 대조. 기존 종결 유지.|
|#35~37|docs/d/REPORT.md 및 기존 GPU 640 원시 Validation으로 G evaluator smoke. F1 Teacher 보류 유지.|
|#38|7a4bea5로 GPU 실측 9건을 기록하고 종료했다.|
|#39|docs/f/results.sha256과 E 원시 예측에서 동일 899 FP 결과를 재현했다.|
|#40, #41|G0/G1 기준 모델과 G2~G5 후보 검증을 각각 관리한다.|

#40은 세 기준 모델과 기존 6개 입력 조합의 재평가, G1 및 백업 검증을 마쳤다. #41은 CUDA gradient, 탐색 2회, 정식 후보 3회, 통계와 미채택 결정을 기록했다. 실험 수행의 완료와 가설 채택을 구분한다. G5는 탐색 통과로 실행 조건 미충족이다.
