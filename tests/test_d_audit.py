import numpy as np
import pandas as pd
from scripts.d_audit import crossed
from scripts.d_teacher import contrast


def test_paired_resampling_cancels_shared_variation():
    d=pd.DataFrame([dict(mode='budget',drive=j,family=f,seed=s,small_L2_n=5,
                   small_L2_hits=(j+s)%4+int(f=='F1')) for j in range(21)
                   for f in ['B2','F1','F2'] for s in (42,123,2026)])
    for result in crossed(d,n=200):
        np.testing.assert_allclose([result['lo'],result['hi']],.2)


def test_edge_background_contrast():
    x=np.array([[[1.,0.]],[[0.,1.]]])
    edge=np.array([[2.,0.]])
    ring=np.array([[False,True]])
    assert contrast(x,edge,ring)==1.
    assert np.isnan(contrast(x,edge*0,ring))
