"""Same GT pair, same P3 mask, both resolutions. Independent of TP selection."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scripts.f_features import targets,SEEDS,YoloBaseline,weights,geometry,region_maps,p3,align


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    data = [r for r in targets() if len(r[-1][0])]
    print(len(data))
    records = []
    for seed in SEEDS:
        nets = [YoloBaseline(str(weights(seed)),s,'cpu') for s in (640,800)]
        for fid,d,g,ig,sets,(i,j) in data:
            path = f'data/data_object_image_2/training/image_2/{fid}.png'
            s,hw = p3(nets[0],path)
            t = align(p3(nets[1],path)[0],hw)
            a,b = geometry(hw,640)
            def box(x):
                return (x.reshape(-1,2)*a+b).reshape(-1,4)
            w = torch.tensor(region_maps(box(g),box(ig))['foreground'],dtype=torch.float32).flatten(1)
            valid = w.sum(1)>0
            def distance(f):
                v = F.normalize(w@f[0].flatten(1).T,dim=1)
                return (1-(v[i]*v[j]).sum(1)).numpy()
            for x,y,u,v in zip(i,j,distance(s),distance(t)):
                ok = bool(valid[x] and valid[y])
                records.append(dict(seed=seed,drive=d,small=sets['small_L2'][[x,y]].any(),
                                    valid=ok,student=u if ok else np.nan,teacher=v if ok else np.nan))
        print(seed)
    tab = pd.DataFrame(records)
    assert len(tab)==3*564
    tab['delta'] = tab.teacher-tab.student
    out = tab.groupby(['seed','drive','small']).agg(n=('valid','size'),kept=('valid','sum'),
                   student=('student','mean'),teacher=('teacher','mean'),delta=('delta','mean'))
    out.to_csv('docs/f/pairs.csv')
    print(tab.groupby('small').agg(n=('valid','size'),kept=('valid','sum'),
          student=('student','mean'),teacher=('teacher','mean'),delta=('delta','mean')))


if __name__=='__main__':
    main()
