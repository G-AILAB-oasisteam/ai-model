"""Validation P3 correspondence in continuous pixel edge coordinates."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scripts.e_infer import SEEDS, weights, YoloBaseline
from scripts.d_eval import targets
from scripts.d_distill import region_maps


def geometry(hw, size):
    wh = np.array(hw[::-1])
    resized = np.rint(wh * (size/max(hw)))
    return resized/wh, (size-resized)//2


def transform(xy, hw, src, dst):
    a,b = geometry(hw,src)
    c,d = geometry(hw,dst)
    return (xy-b)/a*c+d


def align(feature, hw):
    # P3 nominal cell centres; padding shifts cannot be assumed proportional.
    y,x = np.indices((80,80))
    xy = transform((np.stack([x,y],-1)+.5)*8, hw,640,800)
    grid = torch.as_tensor(xy/400-1, device=feature.device,dtype=torch.float32)
    assert feature.shape[-2:] == (100,100)
    return F.grid_sample(feature.detach().float(),grid[None].expand(len(feature),-1,-1,-1),
                         align_corners=False,padding_mode='border')


def p3(net,path):
    out = []
    handle = net.net.model[16].register_forward_hook(lambda m,i,o: out.append(o))
    try:
        im,hw,_ = net.preprocess(path)
        net.forward_raw(im)
        return out[0],hw
    finally:
        handle.remove()


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    data = [r for r in targets() if r[4]['small_L2'].any()]
    assert len(data)==282
    for seed in SEEDS:
        nets = [YoloBaseline(str(weights(seed)),s,'cpu') for s in (640,800)]
        rows = []
        for k,(fid,d,g,ig,sets,_) in enumerate(data):
            path = f'data/data_object_image_2/training/image_2/{fid}.png'
            s,hw = p3(nets[0],path)
            t,_ = p3(nets[1],path)
            a,b = geometry(hw,640)
            def boxes(x):
                return (x.reshape(-1,2)*a+b).reshape(-1,4)
            maps = region_maps(boxes(g),boxes(ig))
            aligned = align(t,hw)
            naive = F.interpolate(t,size=80,mode='bilinear',align_corners=False)
            for j in np.flatnonzero(sets['small_L2']):
                w = torch.tensor(maps['foreground'][j],dtype=torch.float32)
                row = dict(seed=seed,fid=fid,j=j,drive=d,tiny=sets['tiny_L2'][j],
                           valid=w.sum().item()>0,edge_valid=maps['selective'][j].sum()>0)
                if row['valid']:
                    def pool(f):
                        return F.normalize((f*w).sum((2,3)),dim=1)
                    row.update(cos=(pool(s)*pool(aligned)).sum().item(),
                               naive=(pool(s)*pool(naive)).sum().item())
                    near = [i for i,r in enumerate(maps['foreground']) if i!=j and r.sum()
                            and np.all(np.minimum(g[i,2:],g[j,2:])>np.maximum(g[i,:2],g[j,:2]))]
                    if near:
                        for name,f in [('student',s),('teacher',aligned)]:
                            row[name] = min(1-(pool(f)*F.normalize((f*torch.tensor(
                                maps['foreground'][i],dtype=f.dtype)).sum((2,3)),dim=1)).sum().item()
                                for i in near)
                rows.append(row)
            if k%50==0:
                print(seed,k)
        assert len(rows)==400
        pd.DataFrame(rows).to_csv(f'outputs/f/features_{seed}.csv',index=False)


if __name__=='__main__':
    main()
