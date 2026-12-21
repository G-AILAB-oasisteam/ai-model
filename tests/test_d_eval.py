import numpy as np
import pandas as pd
import pytest

from scripts.d_eval import FAMILIES, SEEDS, bootstrap, froc, read_aux


def test_tie_group_froc():
    table=froc(np.array([.8,.8,.2]),np.array([1,0,1]),2,2)
    assert table.loc[table.budget==.4,'recall'].item()==0
    assert table.loc[table.budget==.5,'recall'].item()==1


def test_paired_bootstrap_and_empty_drive():
    rows=[]
    for m in FAMILIES:
        for s in SEEDS:
            for drive,n in enumerate([0,3,6]):
                rows.append(dict(family=m,seed=s,drive=drive,mode='budget',images=4,GT=n,FP=1,
                                 TP=n//3 if m!='F1' else 2*n//3,pairs=n//3,both=0))
    paired,loo=bootstrap(pd.DataFrame(rows),1000)
    row=paired.query("metric=='recall' and comparison=='F1-F2'").iloc[0]
    assert row.lo==pytest.approx(1/3) and row.hi==pytest.approx(1/3)
    assert row.drives==2 and row.samples==9 and 0<row.valid<1000
    assert np.allclose(loo.query("metric=='recall' and comparison=='F1-B2'").estimate,1/3)
    rows[0]['GT']=3
    with pytest.raises(ValueError,match='Unpaired'):
        bootstrap(pd.DataFrame(rows),100)


def test_reject_wrong_kitti_split(tmp_path):
    (tmp_path/'speed.json').write_text('{}')
    (tmp_path/'kitti.json').write_text('{"frames":1117}')
    with pytest.raises(ValueError,match='Validation'):
        read_aux(tmp_path,1124)
