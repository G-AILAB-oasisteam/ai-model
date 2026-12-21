# 기존 A 검증 보완 (#12)

G와 독립된 과거 Random Split A 캐시 감사다. G 방법 선택에는 사용하지 않는다. scripts/g_audit_a.py에서 1123장 전부를 두 번 로드해 torchvision IoU와 별도 greedy 구현, 101-point AP, 실패 분류 우선순위를 적용했다. 재실행 결과가 같았다. [원자료 집계](audit_a.json)와 experiments/yolo11n_baseline의 기존 CSV를 대조했다.

|Level|GT|TP|FN|Recall %|중립 정책 FP|AP50 %|
|---|---:|---:|---:|---:|---:|---:|
|0|1994|1757|237|88.11|1211|86.25|
|1|1271|901|370|70.89|1207|64.84|
|2|784|326|458|41.58|1203|28.56|
|3|118|81|37|68.64|1128|56.97|

TP·FN은 전체 매칭의 레벨별 집계다. FP에 실제 가림 속성이 없으므로 각 레벨을 독립 평가하고 다른 Car와 Van·DontCare에 IoU ≥.5인 잔여 예측을 무시한 FP를 병기한다. FP 열은 합산할 수 없다. L0~2 AP50은 기존과 1e-6 이내 일치했다. L3은 unknown이다.

Confidence .25에서 실제 post-NMS TP/FP 3065/1373, .10에서 3444/4731, .50에서 2379/184다. 저장된 Car 후보에 NMS IoU .5/.7/.9를 적용하면 .25에서 각각 3001/979, 3066/1374, 3147/3786이었다. 원본 캐시는 clipping 이후 좌표와 Car 점수만 남겨 전체 클래스 argmax 및 clipping 이전 NMS를 완전히 복원할 수 없다. 0.7 재구성의 +1/+1을 숨기지 않고 민감도 진단에 한정한다. 새 추론은 수행하지 않았다.

merge_like 73, classification 9, nms_suppression 56, low_confidence 716, localization 235, detection_candidate 13으로 1102건 전부 일치했다. suppression은 후보 기반 추정이므로 실제 억제 원인을 확증하지 않는다. 경계 테스트에서 단독 helper가 threshold 아래 truck/bus도 classification으로 처리할 수 있어 점수 필터를 추가했다. 기존 A 호출부가 미리 필터링했으므로 이전 및 수정 후 classification은 모두 9건이다. 테스트는 confidence .25, IoU .5/.1 양쪽과 중복 우선순위를 확인한다.
