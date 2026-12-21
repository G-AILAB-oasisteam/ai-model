import numpy as np
import pytest
import torch
from scripts.f_features import transform,align,geometry
from scripts.f_probe import configure,losses
from scripts.f_compare import equal_cut,states


def test_correspondence():
    hw = (375,1242)
    p = np.array([[0.,0.],[210.25,119.5],[640.,640.]])
    assert np.allclose(transform(transform(p,hw,640,800),hw,800,640),p)
    scale,pad = geometry(hw,640)
    assert tuple(pad)==(0,223)
    assert np.allclose(scale*[1242,375],[640,193])
    ramp = torch.arange(100.).view(1,1,100,1).expand(1,1,100,100)
    y = transform(np.array([4.,324.]),hw,640,800)[1]
    assert np.isclose(align(ramp,hw)[0,0,40,0],y/8-.5)


def test_equal_fp():
    v = np.array([.91,.8,.6,.6])
    assert (v>=equal_cut(v,2)).sum()==2
    with pytest.raises(ValueError):
        equal_cut(v,3)
    assert set(states(np.array([1,1,0,0],bool),np.array([0,1,0,1],bool)).values())=={1}


@pytest.mark.parametrize('policy,n',[('early',5),('late',6),('full',0),('backbone',11)])
def test_bn(policy,n):
    net = torch.nn.Module()
    net.model = torch.nn.Sequential(*[torch.nn.BatchNorm2d(2) for _ in range(12)])
    for _ in range(2):
        configure(net,policy)
        assert sum(not m.training for m in net.model)==n
        assert all(m.weight.requires_grad==m.training for m in net.model)
        net.eval()


def test_no_teacher_grad():
    s,t = [torch.randn(1,3,3,3,requires_grad=True) for _ in range(2)]
    masks = {k:np.ones((1,3,3)) for k in ('foreground','edge','selective','random')}
    values = dict(losses(s,t,masks,np.array([20]),np.array([2])))
    sum(values.values()).backward()
    assert s.grad.isfinite().all() and t.grad is None and len(values)==8
