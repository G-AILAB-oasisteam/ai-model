"""Train-only local gradient probe. No optimizer or checkpoint writes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import torch
import pandas as pd
import numpy as np
import torch.nn.functional as F
from scripts.f_features import weights,YoloBaseline,geometry,align,p3,region_maps

FROZEN = dict(full=(),backbone=range(11),early=range(5),late=range(5,11))


def configure(net, policy):
    # Reapply after each train() transition, including after validation.
    net.train()
    for i,layer in enumerate(net.model):
        frozen = i in FROZEN[policy]
        layer.train(not frozen)
        for name,p in layer.named_parameters():
            p.requires_grad_(not frozen and 'dfl.conv' not in name)


def losses(s,t,maps,h,occ):
    distance = 1-F.cosine_similarity(s,t.detach(),dim=1)[0]
    yield 'global',distance.mean()
    for mode in ('foreground','small','occluded','edge','selective','random'):
        key = 'foreground' if mode in ('small','occluded') else mode
        w = torch.as_tensor(maps[key],device=s.device,dtype=s.dtype)
        n = w.sum((1,2))
        weight = torch.ones_like(n)
        if mode=='small':
            weight[h<40] = 2
        if mode=='occluded':
            weight[(h<40)&(occ==2)] = 2
        weight = weight*(n>0)
        yield mode,((w*distance).sum((1,2))/n.clamp_min(1e-8)*weight).sum()/weight.sum().clamp_min(1)
    # Teacher-free supervision of relative P3 energy, no learned head.
    mask = torch.as_tensor(maps['foreground'].sum(0)>0,device=s.device,dtype=s.dtype)
    energy = s.square().mean(1)[0]
    yield 'aux_only', F.binary_cross_entropy_with_logits(energy-energy.mean(),mask)


def vector(loss,params):
    grad = torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(v if v is not None else torch.zeros_like(p)).flatten()
                      for p,v in zip(params,grad)])


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    base = YoloBaseline(str(weights(42)),640,'cpu')
    teacher = YoloBaseline(str(weights(42)),800,'cpu')
    teacher.net.requires_grad_(False)
    meta = pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    train = Path('configs/b2/train_ids.txt').read_text().split()
    obj = meta[meta.image_id.isin(train)&(meta.type=='Car')]
    ids = sorted(obj[(obj.bbox_h<40)&(obj.occlusion==2)].image_id.unique())[:3]
    assert len(ids)==3
    rows = []
    for fid in ids:
        path = f'data/data_object_image_2/training/image_2/{fid}.png'
        x,hw,_ = base.preprocess(path)
        t = align(p3(teacher,path)[0],hw)
        cars = obj[obj.image_id==fid]
        ig = meta[(meta.image_id==fid)&meta.type.isin(['Van','DontCare'])]
        a,b = geometry(hw,640)
        def xy(df):
            return (df[['x1','y1','x2','y2']].to_numpy().reshape(-1,2)*a+b).reshape(-1,4)
        g = xy(cars)
        maps = region_maps(g,xy(ig))
        boxes = np.c_[(g[:,:2]+g[:,2:])/2,g[:,2:]-g[:,:2]]/640
        batch = dict(img=x,cls=torch.zeros(len(g),1),batch_idx=torch.zeros(len(g)),
                     bboxes=torch.tensor(boxes,dtype=torch.float32))
        for policy,indices in FROZEN.items():
            net = deepcopy(base.net)
            net.args = SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
            configure(net,policy)
            bn = [(i,m,m.num_batches_tracked.clone(),m.running_mean.clone(),m.running_var.clone())
                  for i,l in enumerate(net.model) for m in l.modules() if isinstance(m,torch.nn.BatchNorm2d)]
            feat = []
            hook = net.model[16].register_forward_hook(lambda m,i,o:feat.append(o))
            try:
                det = net.loss(batch)[0].sum()
            finally:
                hook.remove()
            for i,m,n,u,v in bn:
                assert m.training==(i not in indices) and m.num_batches_tracked==n+int(m.training)
                if not m.training:
                    assert torch.equal(u,m.running_mean) and torch.equal(v,m.running_var)
            params = [p for p in net.parameters() if p.requires_grad]
            gd = vector(det,params)
            for mode,loss in [('off',det*0),*losses(feat[0],t,maps,cars.bbox_h.to_numpy(),cars.occlusion.to_numpy())]:
                ga = vector(loss,params)
                assert torch.isfinite(ga).all() and torch.isfinite(gd).all() and gd.norm()>0
                rows.append(dict(policy=policy,mode=mode,trainable=sum(p.numel() for p in params),
                                 frozen_bn=sum(not m.training for _,m,*_ in bn),det=det.item(),
                                 aux=loss.item(),ratio=(ga.norm()/gd.norm()).item(),
                                 cosine=F.cosine_similarity(gd,ga,dim=0).item() if mode!='off' else np.nan))
            assert not net.model[16]._forward_hooks and set(net.state_dict())==set(base.net.state_dict())
            assert all(p.grad is None for p in teacher.net.parameters())
            print(fid,policy,rows[-1]['trainable'])
    result = pd.DataFrame(rows)
    assert len(result)==108
    result.groupby(['policy','mode']).mean().to_csv('docs/f/probe.csv')


if __name__=='__main__':
    main()
