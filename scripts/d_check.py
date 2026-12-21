"""Independent full-model structural audit. No training."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops
from src.models.d_fusion import install


def profile(net,x):
    count,shapes,hooks=[],{},[]
    def capture(m,args,y):
        if isinstance(m,torch.nn.Conv2d):
            count.append(2*y.numel()*m.weight[0].numel())
        if getattr(m,'i',None) in (2,16,19,22):
            shapes[m.i]=list(y.shape)
    for m in net.modules():
        hooks.append(m.register_forward_hook(capture))
    y=net(x)[0]
    for handle in hooks:
        handle.remove()
    assert list(y.shape)==[1,5,8400] and shapes[16]==[1,64,80,80]
    return y,dict(params=sum(p.numel() for p in net.parameters()),conv_flops=sum(count),
                  gflops=get_flops(net,imgsz=640),shapes=shapes)


def audit():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    coco=YOLO('yolo11n.pt').model
    base=DetectionModel(copy.deepcopy(coco.yaml),nc=1,verbose=False)
    base.load(coco)
    base.eval()
    x=torch.rand(1,3,640,640)
    with torch.no_grad():
        ref,stats=profile(base,x)
    out={'b2':stats}
    for v in ('f1','f2'):
        torch.manual_seed(42)
        net=install(copy.deepcopy(base),v).eval()
        if v=='f1':
            initial=copy.deepcopy(net.state_dict())
        else:
            assert all(torch.equal(p,initial[k]) for k,p in net.state_dict().items())
        with torch.no_grad():
            y,info=profile(net,x)
        torch.testing.assert_close(y,ref,rtol=0,atol=0)
        assert info['params']-stats['params']==4672
        assert info['conv_flops']-stats['conv_flops']==59801600
        net(x)[0].sum().backward()
        grad=net.model[16].branch[1].weight.grad
        assert torch.isfinite(grad).all() and grad.abs().max()>0
        out[v]=info
    return out


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
