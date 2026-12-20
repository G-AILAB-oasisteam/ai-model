"""Build the report from verified artifacts, with no test-based model selection."""
from pathlib import Path
import pandas as pd

root = Path("experiments")
diag = root / "diagnostics"
full = root / "yolo11n_finetune/full"
comp = root / "comparison"
read = pd.read_csv
a = read(root/"a_cuda/overall_metrics.csv").iloc[0]
b = read(full.parent/"eval/overall_metrics.csv").iloc[0]
old = read(root/"yolo11n_baseline/overall_metrics.csv").iloc[0]
for k in ["conf_threshold","nms_iou","tp_iou_threshold","n_gt_car"]:
    assert a[k] == b[k] == old[k], k
objects = read(diag/"objects.csv")
assert objects.detected.sum() == b.TP and len(objects) == b.n_gt_car
trace = read(full/"assignment.csv").drop_duplicates("epoch",keep="last")
history = read(full/"results.csv")
assert len(trace) == len(history) and trace.positive_anchors.sum() > 0
ratio = trace.shared_anchors.sum()/trace.positive_anchors.sum()
miss = objects[objects.detected == 0]
counts = miss.reason.value_counts()
val = read(diag/"val_grid.csv")
assert len(val)==30
def table(df):
    return df.to_markdown(index=False,floatfmt=".4f")
models = {"A":root/"a_cuda", "B":full.parent/"eval"}
def comparison(name):
    df = pd.concat([read(path/(name+".csv")).assign(model=label)
                    for label,path in models.items()],ignore_index=True)
    df.to_csv(comp/(name+"_ab.csv"), index=False)
    return table(df)

ref = read(models["B"]/"per_object_results.csv").set_index(["image_id","gt_id"]).sort_index()
rep = objects.rename(columns={"object_idx":"gt_id"}).set_index(["image_id","gt_id"]).sort_index()
pd.testing.assert_series_equal(ref.detected.astype(int),rep.detected.astype(int))
assert ref.index.is_unique
report = f"""# KITTI 차량 탐지 실험 A와 B

고정된 seed 42의 프레임 분할에서 COCO YOLO11n과 KITTI Car 단일 클래스 학습 모델을 비교했다.
B는 별도 1 epoch 보정 후 원본 가중치에서 시작해 {len(history)} epoch 학습했다.
두 모델 모두 4090에서 640px, confidence 0.25, NMS IoU 0.7, 매칭 IoU 0.5를 사용했다.
Van과 DontCare는 무시 영역으로 처리했다. AP 계산의 예측 하한은 0.01이다.
기존 A 재현율은 {old.recall:.4f}, 동일 장비 재평가 값은 {a.recall:.4f}다.

{table(pd.DataFrame([a,b]).assign(model=['A','B']))}

{(comp/'paired_recall.md').read_text()}

## 동일 장비 추론 성능과 가림별 성능

전처리 및 이미지 읽기 시간을 제외한 전방 계산과 NMS를 측정했다.
배치 1, FP32, 워밍업 10장, 측정 100장이다. 신뢰도와 IoU 평균은 매칭된 객체에 한정된다.

{comparison("inference_benchmark")}

{comparison("occlusion_metrics")}

shared_box_pairs는 한 예측 박스가 두 GT에 각각 IoU 0.5 이상으로 겹치는 쌍의 수다.
두 차량을 모두 탐지한 쌍도 포함하므로 병합 실패 건수로 해석하지 않는다.

{comparison("overlap_metrics")}

{comparison("failure_analysis")}

B의 단일 클래스 구조에서는 다른 차량 클래스 오분류를 직접 관측할 수 없다.
기존 실패 분류표와 아래의 추가 진단은 우선순위와 정의가 다르다.

## 실패 원인과 사례

B 미탐 {len(miss)}건을 매칭 경쟁, NMS 또는 개수 제한, 낮은 점수, 위치 오류, 후보 부족 순서로 분류했다.
후보 하한은 0.001이다. 분류 순서에 따라 중복 원인이 가려질 수 있다.
대표 이미지는 유형별 첫 사례이며 빨간색은 미탐 GT, 초록색은 예측이다.

{table(read(diag/'failure_counts.csv'))}

{table(miss.groupby('reason')[['best_score_iou50','best_iou_conf25','pre_count','post_count']].mean().reset_index())}

## 절단이 없는 차량의 재현율과 두 차량 동시 탐지율

{table(read(diag/'untruncated.csv'))}

{table(read(diag/'pair_recall.csv'))}

## TaskAlignedAssigner

증강된 학습 배치에서 양성 후보 앵커 중 복수 GT가 선택한 비율은 {ratio:.3%}였다.
후보를 모두 잃은 GT 발생 횟수는 {trace.gt_losing_all.sum()}회다.
아래는 최종 선택 체크포인트로 테스트 영상을 다시 할당한 결과다. 학습 시 개별 GT 이력과 연결할 수 없다.

{table(read(diag/'tal_replay.csv'))}

## 검증 세트 민감도

{table(val)}

## 해석 범위 및 후속 실험

미탐 중 가장 많은 유형은 {counts.index[0]}({counts.iloc[0]}건)이었다.
가림과 크기, 절단, 혼잡도는 서로 연관될 수 있다. 프레임 분할은 동일 주행 장면의 유사 프레임 유입을 배제하지 못한다.
단일 시드이며 도메인 적응과 클래스 수 변경 효과가 함께 포함된다.
후속 실험에서는 검증 세트에서 저점수 후보 보정과 고해상도 특징 추가를 각각 단독 적용하고
충돌 해소 방식 변경은 동일 초기화와 증강 조건에서 별도 대조한다.
여러 시드와 주행 구간 단위 외부 평가로 재확인해야 한다.
"""
(comp/"research_report.md").write_text(report)
