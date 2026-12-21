"""Frozen B2 inputs. The local prepare command never trains a model."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CFG=ROOT/'configs/b2'
WORK=ROOT/'outputs/b2'
RUN=ROOT/'experiments/b2'


def read(path):
    return yaml.safe_load(path.read_text())


def dump(path,obj):
    path.write_text(yaml.safe_dump(obj,sort_keys=False))


def link(source,target):
    if not target.exists():
        target.symlink_to(source)
    if not target.samefile(source):
        raise RuntimeError(f'Wrong dataset link: {target}')


def prepare():
    cfg=read(CFG/'train.yaml')
    if cfg['training_seeds'] != [42,123,2026]:
        raise ValueError('Unexpected training protocol')
    source=read(ROOT/'configs/dataset.yaml')
    source['paths']['splits_dir']='configs/b2'
    source['split']=read(CFG/'split.json') | {'method':'drive_disjoint'}
    WORK.mkdir(parents=True,exist_ok=True)
    dump(WORK/'dataset.yaml',source)
    # Private per-split folders prevent Ultralytics cache collisions with A/B.
    base=WORK/'dataset'
    config={'path':str(base),'names':{0:'Car'}}
    for split in ('train','val'):
        images,labels=[base/k/split for k in ('images','labels')]
        for path in (images,labels):
            path.mkdir(parents=True,exist_ok=True)
        ids=(CFG/(split+'_ids.txt')).read_text().split()
        if not ids or len(set(ids))!=len(ids):
            raise ValueError('Empty or duplicated IDs')
        for fid in ids:
            link(ROOT/source['paths']['raw_images_train']/(fid+'.png'),images/(fid+'.png'))
            raw=ROOT/source['paths']['yolo_labels']/(fid+'.txt')
            dest=labels/(fid+'.txt')
            if not dest.exists():
                shutil.copyfile(raw,dest)
            if dest.is_symlink() or dest.read_bytes()!=raw.read_bytes():
                raise RuntimeError('Incorrect training label '+fid)
        for folder,ext in [(images,'png'),(labels,'txt')]:
            if sorted(x.stem for x in folder.glob('*.'+ext))!=ids:
                raise RuntimeError('Unexpected files in '+str(folder))
        config[split]=str(images)
    dump(WORK/'train_data.yaml',config)
    for model in ['a2']+['b'+str(seed) for seed in cfg['training_seeds']]:
        conf=read(ROOT/'configs'/('baseline.yaml' if model=='a2' else 'baseline_finetuned.yaml'))
        conf['experiment']={'name':model,'out_dir':'experiments/b2/'+model}
        conf['inference']['device']='cuda'
        if model!='a2':
            conf['model']['weights']=f'experiments/b2/{model}/full/weights/best.pt'
        dump(WORK/(model+'.yaml'),conf)
    print('B2 config prepared. Train/val only:',config)


def validate_gpu():
    import torch
    import ultralytics
    if not torch.cuda.is_available() or '4090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected RTX 4090')
    if ultralytics.__version__!=read(CFG/'train.yaml')['ultralytics'] or torch.__version__!='2.5.1+cu121':
        raise RuntimeError('B environment mismatch')
    if shutil.which('c++') is None:
        raise RuntimeError('C++ compiler required')
    print(torch.cuda.get_device_name(0),torch.__version__,ultralytics.__version__)


def train(seed):
    from ultralytics import YOLO
    from scripts.trace_assignment import attach
    validate_gpu()
    cfg=read(CFG/'train.yaml')
    if seed not in cfg['training_seeds']:
        raise ValueError('Seed outside protocol')
    project=RUN/f'b{seed}'
    dest=project/'full'
    last=dest/'weights/last.pt'
    best=dest/'weights/best.pt'
    if last.exists():
        import torch
        ck=torch.load(last,map_location='cpu',weights_only=False)
        params=ck['train_args']
        if int(params['seed'])!=seed or params['data']!=str(WORK/'train_data.yaml'):
            raise RuntimeError('Invalid resume target')
        if ck.get('epoch')==-1:
            if not best.exists() or not (dest/'results.csv').exists():
                raise RuntimeError('Incomplete finalized training')
            return
        del ck
    model=YOLO(str(last if last.exists() else ROOT/cfg['model']))
    attach(model,dest/'assignment.csv')
    if last.exists():
        model.train(resume=True,device=0)
    else:
        model.train(data=str(WORK/'train_data.yaml'),project=str(project),name='full',
                    exist_ok=True,seed=seed,**cfg['train'])
    if not all(p.exists() for p in [best,last,dest/'results.csv',dest/'assignment.csv']):
        raise RuntimeError('Incomplete training outputs')


def trace_check():
    for seed in read(CFG/'train.yaml')['training_seeds']:
        base=RUN/f'b{seed}'/'full'
        with (base/'results.csv').open() as f:
            epochs=[int(r['epoch']) for r in csv.DictReader(f)]
        with (base/'assignment.csv').open() as f:
            seen={int(r['epoch']) for r in csv.DictReader(f)}
        if not epochs or epochs!=list(range(1,len(epochs)+1)) or seen!=set(epochs):
            raise RuntimeError('Unexpected training trace for '+str(seed))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','gpu','train','trace'])
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    os.chdir(ROOT)
    if args.action=='train':
        train(args.seed)
    else:
        {'prepare':prepare,'gpu':validate_gpu,'trace':trace_check}[args.action]()
