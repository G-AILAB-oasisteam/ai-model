import numpy as np
import pandas as pd
from scripts.g_report import compare,family,RATES
from scripts.g_backup import required,BASE


def test_paired():
    x=pd.DataFrame(index=pd.MultiIndex.from_product([[42,123,2026],range(21)]))
    for a,b in RATES.values():
        x[a]=0.
        x[b]=np.tile([2]*6+[0]*15,3)
    # TP doubles as the denominator of conditional IoU.
    x['TP']=x.GT/2
    y=x.copy()
    y['both']=x.pairs/2
    result=compare(y,x,1000).set_index('metric')
    assert result.at['Pair','delta']==.5
    assert result.at['Pair','loo_min']==.5
    assert result.at['Pair','holm']==.0625
    assert result.at['Pair','cross_low']==.5
    assert family('base42')==('base',42)
    assert family('b123_800')==('B2_800',123)


def test_required(tmp_path):
    (tmp_path/'pair.decision').write_text('no')
    (tmp_path/'direct.decision').write_text('yes')
    req=required(tmp_path)
    assert BASE/'directfull2026/weights/last.pt' in req
    assert BASE/'pair42/predictions_val.pkl' in req
    assert BASE/'b42_800/kitti.json' in req
    assert BASE/'speed_42_960.json' in req
