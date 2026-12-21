import numpy as np
import pandas as pd
from scripts.b2_stats import threshold, adjusted, paired


def test_score_ties():
    assert threshold([.9,.8,.8,.7],[1,1,0,0],0)==.9
    assert threshold([.9,.8,.8,.7],[1,1,0,0],1)==.8
    assert threshold([.8,.8],[1,0],0)>1


def test_drive_pairs():
    hits=np.array([[1,1,1,1],[0,1,1,1],[1,0,0,0]])
    result=paired(np.array([0,0,1]),np.ones(3,bool),hits,np.array([[2,0],[0,2],[1,1]]))
    row=next(r for r in result if r["comparison"]=="B_mean-a2")
    assert row["estimate"]==0 and row["lo"]<0<row["hi"] and row["drives"]==2


def test_adjusted_support():
    x=pd.DataFrame(dict(height=[1,1,2,2,2,3],conflict=[True,False,True,False,False,True],miss=[1,0,0,0,0,0]))
    assert adjusted(x)==(.5,.4,5)
