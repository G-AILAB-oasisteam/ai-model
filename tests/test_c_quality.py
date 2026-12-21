import numpy as np
from scripts.c_quality import capacity, curve, features, fit_scores
from scripts.c_direction import direction


def test_assignment_bound():
    assert capacity(np.array([[.9,.8],[.7,.1]]),.5)==2
    assert capacity(np.array([[.9,.8]]),.5)==1
    assert capacity(np.empty((0,2)),.5)==0


def test_tied_scores_atomic():
    r,p,fp,_=curve(np.array([.5,.5]),np.array([0,1]),1)
    assert list(zip(r,p,fp))==[(1.,.5,1)]


def test_empty_input():
    b=np.empty((0,4))
    assert features(b,np.array([]),b,np.array([])).shape==(0,6)
    assert direction(b,b).shape==(0,2)


def test_direction_mirror():
    b=np.array([[0,0,4,4],[2,0,6,4]])
    v=np.array([[0,0,1,0],[1,0,0,0]])
    assert np.allclose(direction(b,v),1/3)
    assert np.allclose(direction(b,np.ones_like(v))[:,1],0)


def test_monotone():
    x=np.zeros((20,6))
    x[:,0]=np.linspace(-2,2,20)
    out=fit_scores(x,(x[:,0]>0).astype(int),x)
    for method in ('raw','platt','temperature'):
        assert np.all(np.diff(out[method])>0)
