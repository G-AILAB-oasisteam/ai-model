import pytest
from src.analysis.failure_analysis import classify_missed_cars


@pytest.mark.parametrize('merge,veh,width,score,label',[
    (True,.25,5,.25,'merge_like'), (False,.25,5,.25,'classification'),
    (False,.249,5,.25,'nms_suppression'), (False,0,5,.249,'low_confidence'),
    (False,0,1,.25,'localization'), (False,0,.99,.25,'detection_candidate')])
def test_boundary(merge,veh,width,score,label):
    g=[0,0,10,10]
    result=classify_missed_cars([g,g],[0],[1],[g],[.25 if merge else .249],
                                [g],[veh],[[0,0,width,10]],[score],.25)
    assert result[0]['type']==label
