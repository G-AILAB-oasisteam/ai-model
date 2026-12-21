"""Isolated historical A audit (#12). Never provides inputs to Experiment G."""
from collections import Counter
from pathlib import Path
import pickle,json
import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou,nms

BASE=Path('experiments/yolo11n_baseline')


def overlaps(a,b):
    return box_iou(torch.as_tensor(a,dtype=torch.float64),torch.as_tensor(b,dtype=torch.float64)).nan_to_num().numpy()


def labels(b,s,g,ig):
    u=overlaps(b,g)
    skip=(overlaps(b,ig)>=.5).any(1)
    out=np.where(skip,-2,-1)
    for k in np.argsort(-s):
        if u[k].max(initial=0)>=.5:
            out[k]=u[k].argmax()
            u[:,out[k]]=-1
    return out


def replay():
    pred=pickle.loads((BASE/'predictions_test.pkl').read_bytes())
    ids=Path('data/splits/test_ids.txt').read_text().split()
    assert set(pred)==set(ids) and len(ids)==1123
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    groups={k:v for k,v in meta[meta.image_id.isin(ids)].groupby('image_id')}
    fail=Counter()
    data=[[] for _ in range(4)]
    grid=Counter()
    ng=np.zeros(4,int)
    hit=ng.copy()
    for fid in ids:
        r=groups.get(fid,meta.iloc[:0])
        cols=['x1','y1','x2','y2']
        g=r[r.type=='Car'][cols].values
        o=r[r.type=='Car'].occlusion.values.astype(int)
        ig=r[r.type.isin(['Van','DontCare'])][cols].values
        p=pred[fid]
        b,s=p['car_boxes'],p['car_conf'].astype(float)
        c,q=p['cand_boxes'],p['cand_conf']
        op=s>=.25
        lab=labels(b[op],s[op],g,ig)
        for j in range(4):
            mask=o==j
            ng[j]+=mask.sum()
            hit[j]+=mask[lab[lab>=0]].sum()
            y=labels(b,s,g[mask],np.vstack((ig,g[~mask])))
            data[j].extend(zip(s[y!=-2],y[y!=-2]>=0))
        for i in set(range(len(g)))-set(lab):
            box=g[i:i+1]
            u=overlaps(box,c)[0]
            if (overlaps(box,b[op][lab>=0])>=.5).any():
                why='merge_like'
            elif (overlaps(box,p['veh_boxes'][p['veh_conf']>=.25])>=.5).any():
                why='classification'
            elif (q[u>=.5]>=.25).any():
                why='nms_suppression'
            elif (u>=.5).any():
                why='low_confidence'
            elif (u>=.1).any():
                why='localization'
            else:
                why='detection_candidate'
            fail[why]+=1
        for a in (.1,.25,.5):
            for iou in (None,.5,.7,.9):
                if iou:
                    k=nms(torch.from_numpy(c),torch.from_numpy(q),iou).numpy()[:300]
                    k=k[q[k]>=a]
                    z=labels(c[k],q[k],g,ig)
                else:
                    z=labels(b[s>=a],s[s>=a],g,ig)
                grid[str((a,iou))+' TP']+=int((z>=0).sum())
                grid[str((a,iou))+' FP']+=int((z==-1).sum())
    old=pd.read_csv(BASE/'occlusion_metrics.csv')
    result=[]
    for j,rows in enumerate(data):
        s,y=np.array(rows).T
        tp=y[np.argsort(-s)].cumsum()
        precision=tp/np.arange(1,len(tp)+1)
        ap=float(np.mean([precision[tp/ng[j]>=t].max(initial=0) for t in np.linspace(0,1,101)]))
        if j<3:
            assert ng[j]==old.gt_count[j] and hit[j]==old.tp[j] and abs(ap-old.ap50[j])<1e-6
        result.append(dict(level=j,GT=int(ng[j]),TP=int(hit[j]),FN=int(ng[j]-hit[j]),
                       recall=float(hit[j]/ng[j]),neutral_FP=int(((s>=.25)&(y==0)).sum()),AP50=ap))
    assert dict(fail)==pd.read_csv(BASE/'failure_analysis.csv').head(6).set_index('failure_type')['count'].to_dict()
    return dict(levels=result,failures=fail,thresholds=grid)


if __name__=='__main__':
    a=replay()
    assert a==replay()
    Path('docs/g/audit_a.json').write_text(json.dumps(a,indent=2)+'\n')
    print(a)
