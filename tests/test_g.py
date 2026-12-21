from types import SimpleNamespace
import torch
from scripts.g_launch import deadline
from scripts.g_eval import passes
from src.models.g_loss import penalty,neighbors,PairLoss
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.nn.tasks import DetectionModel


def test_limit():
    assert deadline(.89,0)==27600 and deadline(1.5,0)<=28800
    import pytest
    with pytest.raises(RuntimeError):
        deadline(0,0)


def test_gate():
    a=SimpleNamespace(Pair=.5,L2=.6,mAP=.62,FPPI=.8)
    assert not passes(a,a)
    b=SimpleNamespace(Pair=.51,L2=.6,mAP=.62,FPPI=.81)
    assert passes(a,b)
    b.L2=.59
    assert not passes(a,b)


def test_overlap():
    g=torch.tensor([[[0.,0.,20.,20.],[5.,0.,25.,20.],[0.,0.,0.,0.]]])
    y,i=neighbors(g)
    assert torch.allclose(i,torch.tensor([[.6,.6,0.]]))
    a=g[0,:1]
    b=y[0,:1]
    for k in ('direct','pair'):
        assert penalty(a,a,b,k)==0
        assert penalty(b,a,b,k)>0
    assert penalty(a-(b-a),a,b,'pair')==0
    assert penalty(a,a,a,'pair')==0
    assert neighbors(g[:,:1])[1].sum()==0



def test_gradient(device="cpu"):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net=DetectionModel('yolo11n.yaml',nc=1,verbose=False).to(device).train()
    net.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
    pred=net(torch.rand(2,3,160,160,device=device))
    if isinstance(pred,tuple):
        pred=pred[1]
    batch=dict(batch_idx=torch.tensor([0,0],device=device),cls=torch.zeros(2,1,device=device),
               bboxes=torch.tensor([[.48,.5,.4,.4],[.58,.5,.4,.4]],device=device))
    base=v8DetectionLoss(net)(pred,batch)[0]
    for k in ('pair','direct'):
        fn=PairLoss(net,k)
        loss=fn(pred,batch)[0]
        assert torch.equal(base[1:],loss[1:]) and loss[0]>base[0]
        grad=torch.autograd.grad(loss.sum()-base.sum(),pred['boxes'],retain_graph=True)[0]
        assert grad.isfinite().all() and grad.abs().sum()>0
        for n in (0,1):
            part={key:v[:n] for key,v in batch.items()}
            assert torch.allclose(fn(pred,part)[0],v8DetectionLoss(net)(pred,part)[0])
