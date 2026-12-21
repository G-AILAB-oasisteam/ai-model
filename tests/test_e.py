import pandas as pd
import numpy as np
from scripts.e_eval import GROUPS, choose, paired, RATES, threshold


def test_partition():
    assert set.union(*GROUPS)==set(range(21))
    assert sum(map(len,GROUPS))==21


def test_select_ignores_eval():
    df = pd.DataFrame(dict(fold=[0]*3,size_px=[960,640,800],select_small=[.4,.4,.3],small_L2=[.7,.5,.8]))
    assert choose(df)[0]==640
    df.loc[2,'select_small']=.41
    assert choose(df)[0]==800


def test_tie_budget():
    assert threshold([.9,.8,.8],[1,0,1],0)==.9


def test_cluster():
    rows=[]
    for s in (640,800,960,'selected'):
        for d in range(21):
            row=dict(size_px=s,drive=d)
            for a,b in RATES.values():
                row[a]=int(s!=640)
                row[b]=2
            rows.append(row)
    assert np.allclose(paired(pd.DataFrame(rows))[['low','high','delta','loo_min','loo_max']],.5)
