import numpy as np
import pytest
from scripts.c_equal import select, measure


def test_prefix_with_ties_and_consecutive_hits():
    s=np.array([.3,.3,.3,.3,.3])
    r=np.array([.8,.4,.6,.2,.1])
    fp=np.array([True,False,False,True,False])
    assert select(s,r,fp,1).tolist()==[True,True,True,False,False]
    assert not select(s,r,fp,0).any()
    with pytest.raises(ValueError):
        select(s,r,fp,3)


def test_ignore_and_two_predictions_competing_for_one_car():
    b=np.array([[0,0,4,4],[0,0,4,4],[6,6,8,8]])
    f=[('drive',b,b[:1],b[2:],np.ones((3,1)),None,None,np.array([2]),np.array([4]))]
    result=measure(f,np.array([.8,.8,.9]),[0],1).iloc[0]
    assert result.tp==result.stp==result.fp==1
