"""Pre-training, annotation-only split selection. No model or prediction input."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.matching import pairwise_iou
from src.evaluation.overlap_evaluation import bin_label, BIN_EDGES
from src.analysis.size_occlusion import height_bin, HEIGHT_BINS

SEED=20261221
NAMES=np.array(['train','val','test'])
OUT=Path('configs/b2')
REPORT=Path('docs/b2')
KIT=Path('outputs/review/devkit.zip')
KIT_SHA='ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1'


def mapping():
    assert hashlib.sha256(KIT.read_bytes()).hexdigest()==KIT_SHA
    with zipfile.ZipFile(KIT) as z:
        perm=[int(v) for v in z.read('mapping/train_rand.txt').decode().strip().strip(',').split(',')]
        lines=z.read('mapping/train_mapping.txt').decode().splitlines()
    assert len(lines)==7481 and sorted(perm)==list(range(1,7482))
    rows=[]
    for i,index in enumerate(perm):
        date,drive,frame=lines[index-1].split()
        assert drive.startswith(date+'_drive_')
        rows.append((f'{i:06}',drive,int(frame)))
    return pd.DataFrame(rows,columns=['image_id','drive','frame'])


def features(ids):
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str},float_precision='round_trip')
    cars=meta[meta.type=='Car'].copy()
    assert len(meta)==51865 and len(cars)==28742
    cars['h']=cars.bbox_h.map(height_bin)
    cars['level']='L'+cars.occlusion.astype(str)
    cars['trunc']=np.select([cars.truncation==0,cars.truncation<=.15,cars.truncation<=.3,cars.truncation<=.5],
                            ['T0','T0_15','T15_30','T30_50'],default='T50plus')
    base=pd.DataFrame(index=ids)
    base['images']=1
    base['Car']=cars.groupby('image_id').size().reindex(ids,fill_value=0)
    base['empty']=(base.Car==0).astype(int)
    for key in ['level','h','trunc']:
        base=base.join(pd.crosstab(cars.image_id,cars[key]))
    for _,_,h in HEIGHT_BINS:
        for k in range(4):
            subset=cars[(cars.h==h)&(cars.occlusion==k)]
            base[h+'_L'+str(k)]=subset.groupby('image_id').size()
    base['smallL2']=base['<25px_L2'].fillna(0)+base['25-40px_L2'].fillna(0)
    pairs=[]
    for fid,g in cars.groupby('image_id'):
        if len(g)>1:
            iou=pairwise_iou(g[['x1','y1','x2','y2']].values)
            pairs.extend((fid,bin_label(v)) for v in iou[np.triu_indices(len(g),1)])
    p=pd.DataFrame(pairs,columns=['id','bin'])
    base=base.join(pd.crosstab(p.id,p.bin)).fillna(0).astype(int)
    assert base.Car.sum()==28742 and base.smallL2.sum()==2519 and len(pairs)==80928
    return base


def optimize(frame):
    # Compare deterministic permutations then refine by pairwise whole-drive exchanges.
    drives=frame.copy()
    drives['small_drives']=(frame.smallL2>0).astype(int)
    drives['tiny_drives']=(frame['<25px_L2']>0).astype(int)
    drives['car_sq']=frame.Car**2
    drives['small_sq']=frame.smallL2**2
    weights={'images':14,'Car':12,'L2':5,'smallL2':10,'<25px_L2':9,
             'small_drives':3,'tiny_drives':2,'empty':3,'IoU>=0.5':3,
             'car_sq':.25,'small_sq':.25}
    cols=[k for k in drives if '_L' not in k or k=='<25px_L2']
    w=np.array([weights.get(k,1) for k in cols])
    # Protect held-out estimates from a single dominant drive.
    drives['dominant']=((frame.smallL2>140)|(frame['<25px_L2']>35)).astype(int)
    a=drives[cols+['dominant']].to_numpy(float)
    target=np.array([.70,.15,.15])[:,None]*a.sum(axis=0)
    rng=np.random.default_rng(SEED)
    template=np.repeat([0,1,2],[99,21,21])

    def loss(x):
        delta=(x[...,:-1]-target[:,:-1])/target[:,:-1]
        penalties=30*x[...,1:,-1].sum(axis=-1)
        for metric,minimum in [('small_drives',8),('tiny_drives',6),('smallL2',320),('<25px_L2',65)]:
            penalties+=10*np.square(np.maximum(0,minimum-x[...,1:,cols.index(metric)])).sum(-1)
        return ((delta**2)*w).sum(axis=(-1,-2))+penalties

    pool=[]
    for _ in range(12000):
        group=rng.permutation(template)
        totals=np.array([a[group==s].sum(0) for s in range(3)])
        pool.append((loss(totals),group,totals))
    best=np.inf
    for score,group,totals in sorted(pool,key=lambda v:v[0])[:16]:
        for _ in range(100):
            i,j=np.where(group[:,None]<group[None,:])
            dif=a[i]-a[j]
            m=np.arange(len(i))
            candidates=np.repeat(totals[None],len(i),axis=0)
            candidates[m,group[i]]-=dif
            candidates[m,group[j]]+=dif
            scores=loss(candidates)
            k=scores.argmin()
            if scores[k]>=score-1e-12:
                break
            score,totals=scores[k],candidates[k].copy()
            group[i[k]],group[j[k]]=group[j[k]],group[i[k]]
        if score<best:
            best,choice=score,group.copy()
    print('objective',best)
    return dict(zip(frame.index,NAMES[choice]))


def save_report(name,frame):
    frame.to_csv(REPORT/(name+'.csv'),index=False)
    (REPORT/(name+'.json')).write_text(frame.to_json(orient='records',indent=2)+'\n')
    (REPORT/(name+'.md')).write_text(frame.to_markdown(index=False)+'\n')


def main():
    if (OUT/'manifest.csv').exists():
        raise SystemExit('Frozen manifest exists. Rebuild in a separate clean checkout.')
    ref=mapping().set_index('image_id')
    data=features(ref.index)
    groups=data.groupby(ref.drive).sum()
    assert len(groups)==141
    chosen=optimize(groups)
    ref['split']=ref.drive.map(chosen)
    old={fid:s for s in NAMES for fid in Path(f'data/splits/{s}_ids.txt').read_text().split()}
    ref['random']=ref.index.map(old)
    assert ref.random.notna().all()
    records=[]
    drive_rows=[]
    for kind in ['random','split']:
        for s in NAMES:
            sub=data[ref[kind]==s]
            per=sub.groupby(ref.drive).sum()
            records.append(dict(method=kind,split=s,drives=len(per),pct=round(100*len(sub)/len(data),4),
                                small_drives=int((per.smallL2>0).sum()),tiny_drives=int((per['<25px_L2']>0).sum()),
                                top_small=int(per.smallL2.max()),**sub.sum().to_dict()))
            drive_rows.append(per.reset_index().assign(method=kind,split=s))
    report=pd.DataFrame(records)
    print(report[['method','split','drives','images','Car','L2','smallL2','<25px_L2','small_drives','top_small','empty']].to_string(index=False))
    scan=pd.read_csv('outputs/b2/scan.csv',dtype={'image_id':str}).set_index('image_id')
    assert data.Car.equals(scan.cars)
    out=ref.join(scan).reset_index()[['image_id','split','drive','frame','sha256','label_sha256','cars']]
    for p in [REPORT,OUT]:
        p.mkdir(parents=True,exist_ok=True)
    save_report('comparison',report)
    save_report('by_drive',pd.concat(drive_rows,ignore_index=True))
    out.to_csv(OUT/'manifest.csv',index=False)
    for s in NAMES:
        (OUT/(s+'_ids.txt')).write_text('\n'.join(out.image_id[out.split==s])+'\n')
    (OUT/'split.json').write_text(json.dumps(dict(seed=SEED,devkit_sha256=KIT_SHA,groups=[99,21,21],
         random_candidates=12000,refined=16,ratio=[.7,.15,.15]),indent=2)+'\n')
    files=sorted(OUT.glob('*_ids.txt'))+[OUT/'manifest.csv',OUT/'split.json',Path('yolo11n.pt'),Path('data/metadata/objects_metadata.csv')]
    (OUT/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in files))


if __name__=='__main__':
    main()
