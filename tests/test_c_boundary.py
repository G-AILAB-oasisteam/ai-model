import numpy as np
from scripts.c_boundary import assign,mass


def test_union_and_ring():
    box=np.array([0,0,16,16])
    cells,total=mass(box,np.array([[0,0,4,16],[1,0,4,16]]))
    assert total==192 and sum(cells.values())==128


def test_small():
    weights,ratio=assign(np.array([[7,7,9,9]]),np.empty((0,4)))[0]
    assert len(weights)==4 and sum(weights.values())==1 and ratio==1


def test_tie_and_occlusion():
    empty=np.empty((0,4))
    for b in ([[0,0,4,4],[4,0,8,4]],[[0,0,4,4],[0,0,4,4]]):
        assert assign(np.array(b),empty)==[({},0),({},0)]
