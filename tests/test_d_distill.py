import numpy as np
import pytest
import torch
from scripts.d_distill import auxiliary, region_maps, reduce_mask
from scripts.c_boundary import assign


def test_selective_and_budget():
    boxes=np.array([[0.,0.,31.,29.],[20.,21.,48.,48.]])
    ignore=np.array([[16.,0.,30.,4.]])
    maps=region_maps(boxes,ignore,(6,6))
    for j,(values,_) in enumerate(assign(boxes,ignore)):
        for (x,y),v in values.items():
            a=maps['selective'][j]
            assert a[int(y),int(x)]/a.sum()==pytest.approx(v)
    for m in maps.values():
        assert (m.sum(0)<=64+1e-8).all()
        assert ((m>0).sum(0)<=1).all()
    np.testing.assert_allclose(maps['selective'].sum((1,2)),maps['random'].sum((1,2)))
    for mode in (*maps,'size','global'):
        w,n=reduce_mask(maps,mode,[25,24],[2,0])
        assert w.sum()==pytest.approx(n)
        assert n==(2 if mode=='size' else 1)


def test_empty_and_stop_grad():
    s=torch.randn(2,4,3,3,requires_grad=True)
    t=torch.randn_like(s,requires_grad=True)
    empty=reduce_mask(region_maps([],[],(3,3)),'selective',[],[])
    one=reduce_mask(region_maps([[0,0,8,8]],[],(3,3)),'selective',[20],[2])
    assert auxiliary(s,t,[empty,empty]).item()==0
    auxiliary(s,t,[one,empty]).backward()
    assert t.grad is None and s.grad[0].abs().sum()>0 and s.grad[1].abs().sum()==0


def test_blocked_and_invalid():
    maps=region_maps([[0,0,8,8]],[[0,0,8,8]],(1,1))
    assert reduce_mask(maps,'edge',[20],[1],common=True)[1]==0
    with pytest.raises(ValueError):
        region_maps([[0,0,9,8]],[],(1,1))
