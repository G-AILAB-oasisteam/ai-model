import pickle
import numpy as np
import pandas as pd
from scripts.b2_strata import stratify
from scripts.diagnose import diagnose


def test_diagnostic_precedence():
    box=np.array([.8,.3])
    weak=np.array([.12,.7])
    none=np.array([])
    assert diagnose(box,weak,none,False)['reason']=='low_score'
    assert diagnose(box,weak,none,False)['best_iou_any']==.8
    assert diagnose(box,weak,box,False)['reason']=='matching_competition'
    assert diagnose(box,weak[::-1],none,False,box)['reason']=='max_det'
    assert diagnose(box,weak[::-1],none,False,none)['reason']=='nms_suppression'


def test_empty_car_frame_counts_as_fp(tmp_path):
    pred={f'00000{i}':dict(car_boxes=np.array([[0,0,20,20]]),car_conf=np.array([s])) for i,s in [(0,.9),(1,.8)]}
    (tmp_path/'predictions_test.pkl').write_bytes(pickle.dumps(pred))
    df=pd.DataFrame([dict(image_id='000001',gt_id=0,type='Car',bbox_h=20,occlusion=2,
                          truncation=0,detected=True,x1=0,y1=0,x2=20,y2=20)])
    df.to_csv(tmp_path/'per_object_results.csv',index=False)
    (tmp_path/'overlap_metrics.csv').write_text('iou_bin,pairs,both_detected,overlap_pair_recall\n')
    stratify(tmp_path,pd.DataFrame({'drive':['d','e']},index=list(pred)),df)
    row=pd.read_csv(tmp_path/'strata.csv').query("group=='<25px_L2'").iloc[0]
    assert row.AP50==.5 and row.recall==1 and row["gt"]==1
