"""Use original B2 train config; no Test inference."""
import sys
import json
import torch
from scripts.b2_worker import ROOT,WORK,CFG,read,dump,validate_gpu,prepare
from scripts.e_infer import SEEDS, SIZES, weights
from scripts.e_gpu import benchmark
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

BASE=ROOT/'experiments/g'


def setup():
    validate_gpu()
    prepare()
    for seed in SEEDS:
        weights(seed)
    for name in ['base42','base123','base2026','control42','pair42','direct42']+[
            f'{x}full{s}' for x in ('pair','direct') for s in SEEDS]:
        config=read(ROOT/'configs/baseline_finetuned.yaml')
        config['experiment']=dict(name=name,out_dir='experiments/g/'+name)
        config['model'].update(weights=str(BASE/name/'weights/best.pt'),imgsz=800)
        dump(WORK/(name+'.yaml'),config)


def train(name):
    import re
    kind,seed=re.fullmatch(r'(base|control|pair|direct|pairfull|directfull)(42|123|2026)',name).groups()
    cfg=read(CFG/'train.yaml')
    cfg['train'].update(imgsz=800)
    if kind in ('control','pair','direct'):
        cfg['train']['epochs']=15
    if kind.startswith(('pair','direct')):
        from src.models.g_loss import install
        install(kind.replace('full',''))
    path=BASE/name
    last=path/'weights/last.pt'
    if last.is_file():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        assert ck['train_args']['name']==name and ck['train_args']['seed']==int(seed)
        if ck['epoch']!=-1:
            del ck
            YOLO(last).train(resume=True,device=0)
    else:
        YOLO(ROOT/cfg['model']).train(data=str(WORK/'train_data.yaml'),project=str(BASE),
            name=name,exist_ok=True,seed=int(seed),**cfg['train'])
    assert all((path/p).is_file() for p in ('weights/last.pt','weights/best.pt','results.csv'))


def speed():
    validate_gpu()
    for i,seed in enumerate(SEEDS):
        net=YOLO(weights(seed)).model
        for size in SIZES[i:]+SIZES[:i]:
            r=benchmark(seed,size)
            r.update(params=sum(p.numel() for p in net.parameters()),gflops=get_flops(net,imgsz=size),fps=1000/r['ms'])
            (BASE/f'speed_{seed}_{size}.json').write_text(json.dumps(r))


if __name__=='__main__':
    {'setup':setup,'train':train,'speed':speed}[sys.argv[1]](*sys.argv[2:])
