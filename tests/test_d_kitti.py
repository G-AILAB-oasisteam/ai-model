import numpy as np
import pytest
from scripts.d_kitti import valid_for_kitti


def test_zero_area_without_mutation():
    d={'i':dict(car_boxes=np.array([[0,0,4,0],[3,4,5,6]]),car_conf=np.array([.1,.9]))}
    out,info=valid_for_kitti(d)
    assert len(d['i']['car_boxes'])==2 and info==dict(zero_area=1,maximum=.1)
    assert out['i']['car_conf'].tolist()==[.9]
    d['i']['car_boxes'][0,1]=1
    with pytest.raises(ValueError):
        valid_for_kitti(d)
