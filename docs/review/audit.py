"""Run from repository root using .venv/bin/python docs/review/audit.py. CPU only."""
import hashlib
import pickle
import zipfile
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import yaml

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

archive=Path('outputs/review/devkit.zip')
assert digest(archive)=='ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1'
with zipfile.ZipFile(archive) as z:
    rand=np.fromstring(z.read('mapping/train_rand.txt').decode().strip().strip(','),sep=',',dtype=int)
    mapping=z.read('mapping/train_mapping.txt').decode().splitlines()
print('permutation',len(rand),len(mapping),len(set(rand)),rand.min(),rand.max())
assert rand[0]==7282 and mapping[rand[0]-1].split()[1:]==['2011_09_28_drive_0106_sync','0000000048']
parts={k:set(map(int,Path(f'data/splits/{k}_ids.txt').read_text().split())) for k in ['train','val','test']}
assert sum(map(len,parts.values()))==7481 and set.union(*parts.values())==set(range(7481))
rows=[]
for k,ids in parts.items():
    for i in sorted(ids):
        fields=mapping[rand[i]-1].split()
        if fields:
            rows.append((k,i,fields[1],int(fields[2])))
df=pd.DataFrame(rows,columns=['split','image_id','drive','frame'])
print(df.groupby('split').agg({'image_id':'size','drive':'nunique'}))
print('missing',7481-len(df),'duplicate drive/frame',df.duplicated(['drive','frame']).sum())
for a,b in combinations(parts,2):
    x,y=df[df.split==a],df[df.split==b]
    d=y.merge(x,on='drive')
    distances=(d.frame_x-d.frame_y).abs().groupby(d.image_id_x).min()
    print(a,b,'shared drives',d.drive.nunique(),'same drive frames in latter',len(distances),
          'within 1/2/5/10',[(distances<=j).sum().item() for j in [1,2,5,10]])
    if (a,b)==('train','test'):
        near=distances

root=Path("experiments")
A,B=root/"a_cuda",root/"yolo11n_finetune/eval"
back=next(Path("outputs").glob("backup-*"))
def manifest(name):
    return {p:h for h,p in (line.split(maxsplit=1) for line in (back/name).read_text().splitlines())}
inputs=manifest("inputs.sha256")
images=[h for p,h in inputs.items() if p.endswith(".png")]
print("distinct PNG hashes",len(set(images)))
for p,h in inputs.items():
    if p.endswith("_ids.txt") or p=="yolo11n.pt":
        assert digest(p)==h
results=manifest("results.sha256")
for path in [A,B]:
    for name in ["predictions_test.pkl","per_object_results.csv","experiment_config.yaml","overall_metrics.csv"]:
        assert digest(path/name)==results[str(path/name)]
ca,cb=[yaml.safe_load((p/"experiment_config.yaml").read_text()) for p in (A,B)]
for key in ['dataset','device','split','n_frames']:
    assert ca[key]==cb[key]
for key in ['inference','evaluation','benchmark']:
    assert ca['baseline'][key]==cb['baseline'][key]
assert ca['baseline']['model']['imgsz']==cb['baseline']['model']['imgsz']
meta=pd.read_csv("data/metadata/objects_metadata.csv")
frames=dict(tuple(meta.groupby("image_id")))
def overlaps(boxes, targets):
    boxes=np.asarray(boxes,float).reshape(-1,4)
    targets=np.asarray(targets,float).reshape(-1,4)
    lo=np.maximum(boxes[:,None,:2],targets[:,:2])
    hi=np.minimum(boxes[:,None,2:],targets[:,2:])
    inter=np.maximum(hi-lo,0).prod(axis=-1)
    area=lambda b:(b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(area(boxes)[:,None]+area(targets)-inter,1e-10)

def match(iou,ignore,cut):
    used=set()
    tp=[]
    for row,neutral in zip(iou,ignore):
        eligible=[i for i in np.flatnonzero(row>=cut) if i not in used]
        if eligible:
            used.add(max(eligible,key=row.__getitem__))
            tp.append(1)
        else:
            tp.append(-1 if neutral else 0)
    return used,np.array(tp,dtype=int)

extra=[]
for path in [A,B]:
    pred=pickle.loads((path/'predictions_test.pkl').read_bytes())
    assert sorted(map(int,pred))==sorted(parts['test'])
    obj=pd.read_csv(path/'per_object_results.csv').set_index(['image_id','gt_id'])
    assert obj.index.is_unique and len(obj)==4167
    curves=[[] for _ in range(10)]
    fp=tp=0
    for fid in sorted(pred):
        p=pred[fid]
        frame=frames[int(fid)]
        gt=frame[frame.type=='Car']
        coords=['x1','y1','x2','y2']
        boxes=gt[coords].values
        ign=frame[frame.type.isin(['Van','DontCare'])][coords].values
        scores=p['car_conf']
        order=np.argsort(-scores)
        scores=scores[order]
        post=overlaps(p['car_boxes'][order],boxes)
        neutral=(overlaps(p['car_boxes'][order],ign)>=.5).any(axis=1)
        n=int((scores>=.25).sum())
        hits,flags=match(post[:n],neutral[:n],.5)
        fp+=int((flags==0).sum())
        tp+=len(hits)
        for j in range(10):
            allhits,f=match(post,neutral,(50+5*j)/100)
            curves[j].extend(zip(scores[f>=0],f[f>=0]))
            if not j:
                floor_hits=allhits
        pre=overlaps(p['cand_boxes'],boxes)
        for i,g in enumerate(gt.itertuples()):
            key=(int(fid),g.object_idx)
            assert bool(obj.loc[key,'detected'])==(i in hits)
            if path==A or i in hits:
                continue
            c=p['cand_conf']
            best=c[pre[:,i]>=.5].max(initial=0)
            weak=(pre[:,i][c>=.25]>=.1).any()
            covered=(post[:n,i]>=.5).any()
            reason=('matching_competition' if covered else 'nms_or_max_det' if best>=.25
                    else 'low_score' if best>=.001 else 'localization' if weak else 'no_support')
            extra.append((*key,reason,weak,covered,best,(post[:,i]>=.5).any(),i in floor_hits,
                          pre[:,i].max(initial=0),n))
    aps=[]
    for curve in curves:
        sc,flag=np.array(curve).T
        acc=flag[np.argsort(-sc)].cumsum()
        prec=np.maximum.accumulate((acc/np.arange(1,len(acc)+1))[::-1])[::-1]
        aps.append(np.r_[prec,0][np.searchsorted(acc/4167,np.linspace(0,1,101))].mean())
    print(path,tp,fp,4167-tp,aps[0],aps[5],np.mean(aps))
    metrics=pd.read_csv(path/'overall_metrics.csv').iloc[0]
    assert (tp,fp,4167-tp)==tuple(metrics[['TP','FP','FN']])
    assert np.allclose([aps[0],aps[5],np.mean(aps)],metrics[['AP50','AP75','mAP50_95']].values.astype(float),atol=.000051)
miss=pd.DataFrame(extra,columns=['image_id','gt_id','primary','weak','covered','best','survived','floor_tp','maxiou','n'])
diag=pd.read_csv(root/'diagnostics/objects.csv').rename(columns={'object_idx':'gt_id'})
obj=obj.reset_index().merge(diag[['image_id','gt_id','reason','tal_before','tal_after','tal_shared']],validate='1:1')
assert len(obj)==4167 and (obj.detected==(obj.reason=='hit')).all()
m=miss.merge(obj,validate='1:1')
assert len(m)==220 and (m.primary==m.reason).all()
print(pd.crosstab(m.reason,m.failure_type).to_string())
print(m.groupby('reason')[['weak','covered','survived','floor_tp']].sum())
print('max post',m.n.max())
low=m[m.reason=='low_score']
print('images',low.image_id.nunique(),'truncated', (low.truncation>0).sum())
print(pd.crosstab(pd.cut(low.best,[0,.01,.05,.1,.2,.25],right=False),low.occlusion).to_string())
print(pd.crosstab(low.survived,low.floor_tp))
print(pd.crosstab(low.maxiou>=.7,low.floor_tp))
print(pd.crosstab(low.max_overlap_iou>=.5,low.floor_tp))
print(pd.crosstab(low.tal_shared>0,low.floor_tp))
obj['height']=pd.cut(obj.bbox_h,[0,25,40,70,np.inf],right=False)
obj['low']=obj.reason=='low_score'
obj['miss']=~obj.detected
obj['conflict']=obj.tal_shared>0
print(obj.groupby(['height','occlusion'],observed=True).agg(n=('low','size'),low=('low','sum'),miss=('miss','sum')).to_string())
print(obj.groupby(['occlusion','conflict']).agg(n=('low','size'),low=('low','sum'),miss=('miss','sum')).to_string())
print(obj[obj.occlusion==2].groupby(['height','conflict'],observed=True).miss.agg(['size','sum','mean']))
print('lost all',((obj.tal_before>0)&(obj.tal_after==0)).sum())
print('trace',pd.read_csv(root/'yolo11n_finetune/full/assignment.csv').sum().to_dict())
obj['near']=obj.image_id.map(near).fillna(np.inf)
obj['A']=pd.read_csv(A/'per_object_results.csv').set_index(['image_id','gt_id']).detected.reindex(pd.MultiIndex.from_frame(obj[['image_id','gt_id']])).values
print(obj.groupby(pd.cut(obj.near,[-1,1,5,10,1e6,np.inf]),observed=True).agg(n=('low','size'),A=('A','mean'),B=('detected','mean')))
dr=obj.merge(df[df.split=='test'],on='image_id',validate='m:1')
dr['gain']=dr.detected.astype(int)-dr.A.astype(int)
ds=dr.groupby('drive').gain.agg(['sum','size']).reindex(df[df.split=='test'].drive.unique(),fill_value=0).values
v=ds[np.random.default_rng(42).integers(len(ds),size=(10000,len(ds)))].sum(axis=1)
print('drive bootstrap',np.quantile(v[:,0]/v[:,1],[.025,.975]))
print("unseen drive GT",len(obj[obj.near==np.inf]))
print("TAL lost all by reason",obj[(obj.tal_before>0)&(obj.tal_after==0)].reason.value_counts().to_dict())
print("max saved post count",max(len(p['car_conf']) for p in pred.values()))
print('low score bins vs floor',pd.crosstab(pd.cut(low.best,[0,.01,.05,.1,.2,.25],right=False),low.floor_tp))
print('pre .7 and score max overlap', (low.maxiou>=.7).sum())
print("floor flags",np.unique(np.asarray(curves[0])[:,1],return_counts=True))
# Direct standardization within L2 across height bins, a descriptive adjustment.
l2=obj[obj.occlusion==2]
weights=l2.height.value_counts(normalize=True,sort=False)
means=l2.groupby(['height','conflict'],observed=True).miss.mean().unstack()
print('L2 standardized miss',means.mul(weights,axis=0).sum().to_dict())
print('L2 under 70 standardized',means.iloc[:3].mul(weights.iloc[:3]/weights.iloc[:3].sum(),axis=0).sum().to_dict())
unseen=parts['test']-set(near.index)
assert len(unseen)==5
for fid in unseen:
    label=Path(f'data/training/label_2/{fid:06}.txt')
    assert digest(label)==inputs[str(label)]
    assert not any(line.startswith('Car ') for line in label.read_text().splitlines())
print('raw Car-free test frames on unseen drives',sorted(unseen))
print('L2 fraction of low-score vs GT',len(low[low.occlusion==2]),len(obj[obj.occlusion==2]))
print('low score by object height',obj.groupby(obj.bbox_h<40).low.agg(['sum','size']))
print('loss full conflicts',obj.groupby('conflict').miss.agg(['sum','size']))
print('total drives',df.drive.nunique())
