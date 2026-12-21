"""Frozen Validation: cross-drive operating point, equal FP and per-drive counts."""
import json,pickle,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scripts.d_eval import targets,threshold,iou_matrix,match_one_to_one,pr_curve_and_ap,froc
from scripts.e_eval import GROUPS
from scripts.f_compare import equal_cut

ROOT=Path('experiments/g')
RATES={'recall':('TP','GT'),'FPPI':('FP','images'),'Pair':('both','pairs'),'one':('single','pairs'),
       'IoU':('iou_sum','TP')}
for key in ['L0','L1','L2','L3','small_L2','tiny_L2','tr0','tr1','tr2','isolated_L2','paired_L2',
            'small_L0','large_L2','paired_L0']:
    RATES[key]=(key+'_hit',key+'_n')
for b in ['30','50','70']:
    RATES['pair'+b]=('both'+b,'n'+b)
    RATES['one'+b]=('single'+b,'n'+b)


def rates(t):
    r={k:t[a]/t[b] if t[b] else np.nan for k,(a,b) in RATES.items()}
    r['precision']=t.TP/max(t.TP+t.FP,1)
    r['F1']=2*t.TP/(t.GT+t.TP+t.FP)
    return r


def reasons(p,g,detected,cut):
    pre=iou_matrix(g,p['cand_boxes'])
    post=iou_matrix(g,p['car_boxes'][p['car_conf'].astype(float)>=cut])
    score=p['cand_conf'].astype(float)
    for j in np.flatnonzero(~detected):
        good=pre[j]>=.5
        if (post[j]>=.5).any():
            label='competition'
        elif (score[good]>=cut).any():
            label='suppression_or_cap'
        elif good.any():
            label='low'
        elif (pre[j,score>=cut]>=.1).any():
            label='localization'
        else:
            label='no_support'
        yield j,label


def analyze(path):
    pred=pickle.loads((path/'predictions_val.pkl').read_bytes())
    frames=targets()
    assert set(pred)=={r[0] for r in frames}
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    tr=meta[meta.type=='Car'].groupby('image_id').truncation.apply(np.array).to_dict()
    hits=[]
    rank=[]
    for fid,d,g,ig,m,(a,b) in frames:
        p=pred[fid]
        s=p['car_conf'].astype(float)
        boxes=p['car_boxes']
        assert np.isfinite(boxes).all() and ((s>=0)&(s<=1)).all()
        for i in range(10):
            z=match_one_to_one(boxes,s,g,ig,(50+5*i)/100)
            y=z['pred_label']
            if not i:
                hit=np.r_[s,-1][z['gt_match_pred']]
                fp=s[y=='fp']
                ious=z['gt_match_iou']
            rank.append((d,i,s[y!='ignore'],y[y!='ignore']=='tp'))
        for i in range(4):
            mask=m[f'L{i}']
            z=match_one_to_one(boxes,s,g[mask],np.vstack([ig,g[~mask]]))
            y=z['pred_label']
            rank.append((d,10+i,s[y!='ignore'],y[y!='ignore']=='tp'))
        q=tr.get(fid,np.empty(0))
        member=np.isin(np.arange(len(g)),np.r_[a,b])
        m.update(tr0=q<=.15,tr1=(q>.15)&(q<=.3),tr2=q>.3,paired_L2=member&m['L2'],
                 isolated_L2=~member&m['L2'],paired_L0=member&m['L0'],large_L2=m['L2']&~m['small_L2'])
        hits.append((d,fid,g,hit,fp,m,a,b,iou_matrix(g,g)[a,b],ious,member))
    def curve(group,j):
        x,y=zip(*[(s,t) for d,k,s,t in rank if k==j and d in group])
        return np.concatenate(x),np.concatenate(y)
    all_d=set(range(21))
    cut=threshold(*curve(GROUPS[1],0),int(.8*sum(r[0] in GROUPS[1] for r in hits)))
    v,y=curve(all_d,0)
    eq=equal_cut(v[~y],899)
    froc(v,y,1124,4385).to_csv(path/'froc.csv',index=False)
    metrics=[]
    drives=[]
    for mode,c in [('fixed',cut),('equal',eq),('025',.25)]:
        records=[]
        for d,fid,g,h,fp,m,a,b,iou,ious,member in hits:
            ok=h>=c
            both=ok[a]&ok[b]
            one=ok[a]^ok[b]
            r=Counter(dict(drive=d,images=1,GT=len(h),TP=ok.sum(),FP=(fp>=c).sum(),
                           pairs=len(a),both=both.sum(),single=one.sum(),iou_sum=ious[ok].sum()))
            for k,mask in m.items():
                r[k+'_n']=mask.sum()
                r[k+'_hit']=ok[mask].sum()
            for k,mask in [('30',iou<.5),('50',(iou>=.5)&(iou<.7)),('70',iou>=.7)]:
                r['n'+k]=mask.sum()
                r['both'+k]=(both&mask).sum()
                r['single'+k]=(one&mask).sum()
            for j,label in reasons(pred[fid],g,ok,c):
                r['fn_'+label]+=1
                if member[j]:
                    r['overlap_'+label]+=1
            records.append(dict(r))
        df=pd.DataFrame(records).fillna(0).groupby('drive').sum()
        assert df.pairs.sum()==564 and (mode!='equal' or df.FP.sum()==899)
        drives.append(df.reset_index().assign(mode=mode))
        for group,ds in [('all',all_d),('A',GROUPS[0]),('C',GROUPS[2])]:
            t=df.loc[sorted(ds)].sum()
            r=dict(mode=mode,group=group,cut=c,**t.to_dict(),**rates(t))
            if mode=='fixed':
                aps=[pr_curve_and_ap(*curve(ds,j),t.GT if j<10 else t[f'L{j-10}_n'])[2] for j in range(14)]
                r.update(AP50=aps[0],AP75=aps[5],mAP=np.mean(aps[:10]),**{f'AP50_L{i}':aps[10+i] for i in range(4)})
                if group=='all':
                    kit=json.loads((path/'kitti.json').read_text())
                    assert kit['frames']==1124
                    r.update({'R40_'+k:kit[k] for k in ['easy','moderate','hard']})
            metrics.append(r)
    pd.concat(drives).to_csv(path/'drives.csv',index=False)
    pd.DataFrame(metrics).to_csv(path/'metrics.csv',index=False)
    print(path.name,cut,metrics[1]['single'],metrics[1]['Pair'])


def passes(base,candidate):
    return (candidate.Pair-base.Pair>=.01-1e-10 and candidate.L2>=base.L2 and
            candidate.mAP>=base.mAP-.01 and candidate.FPPI<=base.FPPI+.05)


def select(name):
    def read(model):
        return pd.read_csv(ROOT/model/'metrics.csv').query("group=='A' and mode=='fixed'").iloc[0]
    base=read('control42')
    cand=read(name+'42')
    ok=passes(base,cand)
    (ROOT/(name+'.decision')).write_text('yes' if ok else 'no')
    print(name,ok)


if __name__=='__main__':
    if sys.argv[1]=='select':
        select(sys.argv[2])
    else:
        analyze(ROOT/sys.argv[1])
