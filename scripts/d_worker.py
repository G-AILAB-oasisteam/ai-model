"""Validation-only D worker, using the exact B2 trainer settings."""
import json
from pathlib import Path
import sys
import time
import statistics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.b2_worker import ROOT, WORK, CFG, read, dump, validate_gpu, prepare
from src.models.d_fusion import FusionTrainer, Residual
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
import torch

BASE = ROOT/'experiments/d'
MODELS = [prefix+str(s) for s in [42,123,2026] for prefix in ['b','f1_','f2_']]


def setup():
    validate_gpu()
    prepare()
    for name in MODELS:
        config = read(ROOT/'configs/baseline_finetuned.yaml')
        config['experiment'] = dict(name=name,out_dir='experiments/d/'+name)
        config['model']['weights'] = str(weights(name))
        dump(WORK/(name+'.yaml'),config)


def weights(name):
    if name.startswith('b'):
        return Path('/workspace/ai-model-b2/experiments/b2')/name/'full/weights/best.pt'
    return BASE/name/'weights/best.pt'


def train(name):
    assert name in MODELS and not name.startswith('b')
    seed = int(name.split('_')[1])
    cfg = read(CFG/'train.yaml')
    path = BASE/name
    last = path/'weights/last.pt'
    if last.is_file():
        ck = torch.load(last,map_location='cpu',weights_only=False)
        assert ck['train_args']['seed']==seed and ck['train_args']['name']==name
        if ck['epoch']==-1:
            assert weights(name).is_file() and (path/'results.csv').is_file()
            return
        del ck
        YOLO(last).train(trainer=FusionTrainer,resume=True,device=0)
    else:
        YOLO(ROOT/cfg['model']).train(trainer=FusionTrainer,
            project=str(BASE),name=name,exist_ok=True,seed=seed,
            data=str(WORK/'train_data.yaml'),**cfg['train'])
    assert weights(name).is_file() and last.is_file() and (path/'results.csv').is_file()


@torch.no_grad()
def speed(name):
    assert name in MODELS
    net=YOLO(weights(name)).model.float().eval()
    if name.startswith('f'):
        assert isinstance(net.model[16],Residual) and net.model[16].variant==name.split('_')[0]
    params=sum(p.numel() for p in net.parameters())
    assert params==(2604883 if name.startswith('b') else 2609555)
    gf=get_flops(net,imgsz=640)
    torch.manual_seed(42)
    net=net.cuda()
    x=torch.rand(1,3,640,640,device='cuda')
    for _ in range(50):
        net(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(500):
        t=time.perf_counter()
        net(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
    ms=statistics.mean(times)
    result=dict(params=params,gflops=gf,ms=ms,fps=1000/ms,
        peak_mb=torch.cuda.max_memory_allocated()/2**20,p50=statistics.median(times),
        p95=sorted(times)[474],batch=1,warmup=50,reps=500,precision='float32')
    (BASE/name/'speed.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    {'train':train,'prepare':setup,'speed':speed}[sys.argv[1]](*sys.argv[2:])
