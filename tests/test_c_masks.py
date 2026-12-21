import numpy as np
from scripts.c_masks import compare
from scripts.c_boundary import assign


def test_whole_vs_edge():
    box=np.array([[0.,0,16,16]])
    ignore=np.empty((0,4))
    assert compare(box,ignore,False,False)[2][0]==1
    assert compare(box,ignore,True,False)[2][0]==.75


def test_ignore_and_equivalence():
    boxes=np.array([[0.,0,16,16],[12,0,32,12]])
    ignore=np.array([[0.,0,16,16]])
    counts,frac,_=compare(boxes,ignore,True,True)
    baseline=assign(boxes,ignore)
    assert counts[0]==0
    assert compare(boxes,ignore,True,False)[0][0]>0
    np.testing.assert_allclose(frac,[ratio for _,ratio in baseline])
