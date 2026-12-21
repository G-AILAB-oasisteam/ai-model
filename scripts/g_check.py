"""Independent local data, training and inference artifact checks after Stop."""
from scripts.g_report import BASE,DEST,OUT,names,verify,SEEDS
from scripts.g_eval import targets,passes
from scripts.b2_launch import sha
from scripts.e_infer import weights
from pathlib import Path
import torch
import pickle
import pandas as pd
import numpy as np
import yaml


def main():
    print(verify(DEST))
    ids={x[0] for x in targets()}
    root=DEST/BASE
    expected=yaml.safe_load(Path('configs/b2/train.yaml').read_text())['train']
    checks=[]
    for s in SEEDS:
        weights(s)
    for name in names(root):
        folder=root/name
        pred=pickle.loads((folder/'predictions_val.pkl').read_bytes())
        assert set(pred)==ids
        for p in pred.values():
            for k in ('cand','car'):
                assert p[k+'_boxes'].shape==(len(p[k+'_conf']),4)
                assert np.isfinite(p[k+'_boxes']).all() and ((p[k+'_conf']>=0)&(p[k+'_conf']<=1)).all()
        if '_' in name:
            continue
        cfg=yaml.safe_load((folder/'args.yaml').read_text())
        short=name in ('control42','pair42','direct42')
        for key,value in dict(expected,imgsz=800,epochs=15 if short else 100).items():
            assert str(cfg[key])==str(value) or cfg[key]==value, (key,cfg[key],value)
        report=pd.read_csv(folder/'results.csv')
        assert list(report.epoch)==list(range(1,len(report)+1))
        for which in ('best','last'):
            path=folder/'weights'/(which+'.pt')
            ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['train_args']['seed']==cfg['seed']
            model=ck['model'].float().eval()
            assert sum(p.numel() for p in model.parameters())==2604883
            assert all(torch.isfinite(v).all() for v in model.parameters())
            with torch.inference_mode():
                y=model(torch.zeros(1,3,800,800))[0]
                assert y.shape==(1,5,13125) and y.isfinite().all()
            checks.append(dict(model=name,checkpoint=which,seed=cfg['seed'],epoch_count=len(report),
                               sha256=sha(path),parameters=2604883))
    pd.DataFrame(checks).to_csv(OUT/'checkpoints.csv',index=False)
    print(len(checks),'verified CPU forward checks')


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
