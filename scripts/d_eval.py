"""Experiment D validation-only reports from trusted, locally produced caches."""
import argparse
import json
from pathlib import Path
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.b2_stats import threshold
from src.evaluation.matching import iou_matrix, match_one_to_one
from src.evaluation.metrics import pr_curve_and_ap

SEEDS = (42, 123, 2026)
FAMILIES = ('B2', 'F1', 'F2')
BUDGET = .8


def targets():
    manifest = pd.read_csv(ROOT/'configs/b2/manifest.csv', dtype={'image_id': str})
    val = manifest.query("split=='val'").set_index('image_id')
    ids = (ROOT/'configs/b2/val_ids.txt').read_text().split()
    if len(ids) != 1124 or ids != list(val.index) or val.drive.nunique() != 21:
        raise ValueError('Expected frozen Validation split')
    meta = pd.read_csv(ROOT/'data/metadata/objects_metadata.csv', dtype={'image_id': str})
    groups = dict(tuple(meta[meta.image_id.isin(ids)].groupby('image_id')))
    drives = sorted(val.drive.unique())
    rows = []
    cols = ['x1','y1','x2','y2']
    for fid in ids:
        frame = groups.get(fid, meta.iloc[:0])
        cars = frame[frame.type == 'Car']
        boxes = cars[cols].to_numpy(float)
        ign = frame[frame.type.isin(['Van','DontCare'])][cols].to_numpy(float)
        occ = cars.occlusion.to_numpy()
        h = cars.bbox_h.to_numpy()
        subsets = {f'L{k}': occ==k for k in range(4)}
        for level in [0, 2]:
            subsets[f'small_L{level}'] = (h<40)&(occ==level)
            subsets[f'tiny_L{level}'] = (h<25)&(occ==level)
            subsets[f'mid_L{level}'] = (h>=25)&(h<40)&(occ==level)
        pairs = np.where(np.triu(iou_matrix(boxes,boxes)>=.30,1))
        rows.append((fid,drives.index(val.at[fid,'drive']),boxes,ign,subsets,pairs))
    if sum(len(r[2]) for r in rows)!=4385 or sum(r[4]['small_L2'].sum() for r in rows)!=400:
        raise ValueError('GT mismatch')
    return rows


def froc(s, y, n, total):
    order = np.argsort(-s,kind='stable')
    ends = np.r_[np.diff(s[order])!=0, True]
    tp = np.cumsum(y[order])[ends]
    fp = np.cumsum(1-y[order])[ends]
    grid = np.unique(np.r_[np.linspace(0,2,201),BUDGET])
    ix = np.searchsorted(fp,grid*n+1e-10,side='right')
    return pd.DataFrame(dict(budget=grid,FPPI=np.r_[0,fp][ix]/n,recall=np.r_[0,tp][ix]/total))


def read_aux(path, frames):
    speed = json.loads((path/'speed.json').read_text())
    kitti = json.loads((path/'kitti.json').read_text())
    if kitti['frames'] != frames:
        raise ValueError('KITTI must use Validation')
    stats = {k:float(speed[k]) for k in ('params','gflops','ms','fps','peak_mb')}
    if not all(np.isfinite(v) and v>0 for v in stats.values()):
        raise ValueError('Invalid device metrics')
    for k in ('easy','moderate','hard'):
        value = float(kitti[k])
        if not 0<=value<=1:
            raise ValueError('Invalid KITTI AP')
        stats['R40_'+k] = value
    return stats


def evaluate(path, frames):
    common = read_aux(path,len(frames))
    pred = pickle.loads((path/'predictions_val.pkl').read_bytes())
    if set(pred)!={f[0] for f in frames}:
        raise ValueError('Validation predictions missing or extra IDs')
    total = sum(len(f[2]) for f in frames)
    scores,flags = [[] for _ in range(10)],[[] for _ in range(10)]
    hits = []
    for fid,drive,gt,ig,sets,pairs in frames:
        p = pred[fid]
        b = np.asarray(p['car_boxes'],float)
        s = np.asarray(p['car_conf'],float)
        if b.shape!=(len(s),4) or not np.isfinite(b).all() or not ((s>=0)&(s<=1)).all():
            raise ValueError('Invalid predictions')
        for j in range(10):
            m = match_one_to_one(b,s,gt,ig,(50+j*5)/100)
            lab = m['pred_label']
            scores[j].extend(s[lab!='ignore'])
            flags[j].extend(lab[lab!='ignore']=='tp')
            if not j:
                hits.append((drive,np.r_[s,-1][m['gt_match_pred']],s[lab=='fp'],sets,pairs))
    ap = [pr_curve_and_ap(a,b,total)[2] for a,b in zip(scores,flags)]
    common.update(AP50=ap[0], AP75=ap[5], mAP50_95=np.mean(ap))
    s,y = np.asarray(scores[0]),np.asarray(flags[0],int)
    cut = threshold(s,y,int(BUDGET*len(frames)))
    points,groups = [],[]
    for mode,c in [('fixed',.25),('budget',cut)]:
        records = []
        for d,h,fp,sets,(a,b) in hits:
            detected = h>=c
            row = dict(drive=d,images=1,GT=len(h),TP=detected.sum(),FP=(fp>=c).sum(),
                       pairs=len(a),both=(detected[a]&detected[b]).sum())
            for k,mask in sets.items():
                row[k+'_n']=mask.sum()
                row[k+'_hits']=detected[mask].sum()
            records.append(row)
        by_drive = pd.DataFrame(records).groupby('drive').sum()
        t = by_drive.sum()
        if mode=='budget' and t.FP>int(BUDGET*len(frames)):
            raise ValueError('Excess FP')
        p = t.TP/max(t.TP+t.FP,1)
        rec = t.TP/t.GT
        point = dict(common,mode=mode,threshold=c,GT=t.GT,TP=t.TP,FP=t.FP,FN=t.GT-t.TP,
                     precision=p,recall=rec,F1=2*t.TP/(t.GT+t.TP+t.FP),
                     FPPI=t.FP/t.images,Pair=t.both/t.pairs)
        for k in sets:
            point[k]=t[k+'_hits']/t[k+'_n']
        points.append(point)
        groups.append(by_drive.reset_index().assign(mode=mode))
    return pd.DataFrame(points),pd.concat(groups),froc(s,y,len(frames),total)


def bootstrap(drives, n=10000):
    """Resample paired sequences including empty drives. Seed stays paired within drive."""
    result,leave=[],[]
    for mode,df in drives.groupby('mode'):
        stacked = df.groupby(['drive','family']).sum(numeric_only=True)
        k = df.drive.nunique()
        boot = np.random.default_rng(42).multinomial(k,np.full(k,1/k),size=n)
        weights = np.vstack([np.ones(k),1-np.eye(k),boot])
        metrics = {'recall':('TP','GT'),'Pair':('both','pairs'),'FPPI':('FP','images')}
        metrics.update({key[:-2]:(key[:-2]+'_hits',key) for key in stacked if key.endswith('_n')})
        values = {}
        denominators = {}
        for metric,(num,den) in metrics.items():
            m = stacked[den].unstack()[list(FAMILIES)].to_numpy()
            if not np.all(m==m[:,:1]):
                raise ValueError('Unpaired denominator')
            denominators[metric] = m[:,0]/len(SEEDS)
            totals = weights@m
            hits = weights@stacked[num].unstack()[list(FAMILIES)].to_numpy()
            values[metric]=np.divide(hits,totals,out=np.full_like(hits,np.nan),where=totals>0)
        # Direct standardization to pooled small L2 height distribution.
        if 'tiny_L2' in values:
            frac = denominators['tiny_L2'].sum()/denominators['small_L2'].sum()
            values['L2_vs_L0_std'] = (frac*(values['tiny_L2']-values['tiny_L0'])+
                                      (1-frac)*(values['mid_L2']-values['mid_L0']))
            denominators['L2_vs_L0_std']=denominators['small_L2']
        for metric,x in values.items():
            den=denominators[metric]
            contrasts={f:x[:,j] for j,f in enumerate(FAMILIES)}
            contrasts.update({'F1-F2':x[:,1]-x[:,2],'F1-B2':x[:,1]-x[:,0]})
            for name,est in contrasts.items():
                reps=est[k+1:]
                valid=reps[np.isfinite(reps)]
                low,high=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan]*2
                loo=est[1:k+1]
                row=dict(mode=mode,metric=metric,comparison=name)
                result.append(dict(row,estimate=est[0],lo=low,hi=high,valid=len(valid),samples=den.sum(),
                                   drives=(den>0).sum(),largest_share=den.max()/den.sum() if den.sum() else np.nan,
                                   loo_min=np.nanmin(loo) if np.isfinite(loo).any() else np.nan,
                                   loo_max=np.nanmax(loo) if np.isfinite(loo).any() else np.nan))
                leave.extend(dict(row,omitted=j,estimate=v) for j,v in enumerate(loo))
    return pd.DataFrame(result),pd.DataFrame(leave)


def report(base):
    frames=targets()
    out=base/'report'
    out.mkdir(parents=True,exist_ok=True)
    records,drives,curves=[],[],[]
    for family in FAMILIES:
        for seed in SEEDS:
            model=('b' if family=='B2' else family.lower()+'_')+str(seed)
            print(model,flush=True)
            points,detail,curve=evaluate(base/model,frames)
            for group,table in zip([records,drives,curves],[points,detail,curve]):
                group.append(table.assign(family=family,seed=seed))
    df,d,f=[pd.concat(group,ignore_index=True) for group in [records,drives,curves]]
    summary = df.drop(columns='seed').groupby(['mode','family']).agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    paired,loo=bootstrap(d)
    for key,tab in dict(metrics=df,summary=summary.reset_index(),paired=paired,lodo=loo,
                        drives=d,froc=f).items():
        tab.to_csv(out/(key+'.csv'),index=False)
    fig,ax=plt.subplots(figsize=(6.4,4.3),layout='constrained')
    for fam,sub in f.groupby('family'):
        line=sub.groupby('budget').recall.agg(['mean','std'])
        ax.plot(line.index,line['mean'],label=fam)
        ax.fill_between(line.index.to_numpy(),(line['mean']-line['std']).to_numpy(),
                        (line['mean']+line['std']).to_numpy(),alpha=.12)
    ax.axvline(BUDGET,ls=':',color='black')
    ax.set(xlabel='False positives per image (budget)',ylabel='Recall',title='Validation · mean ± SD across three seeds')
    ax.legend()
    for ext in ['png','pdf']:
        fig.savefig(out/('froc.'+ext),dpi=220)
    plt.close(fig)
    x=paired[(paired['mode']=='budget')&paired.metric.isin(['recall','L2','small_L2','Pair'])&
             paired.comparison.isin(['F1-F2','F1-B2'])].copy()
    fig,ax=plt.subplots(figsize=(6.5,4.2),layout='constrained')
    ax.axvline(0,color='gray',ls=':')
    for j,r in enumerate(x.itertuples()):
        ax.plot([100*r.lo,100*r.hi],[j,j],color='steelblue')
        ax.scatter(100*r.estimate,j,color='navy')
    ax.set(yticks=range(len(x)),yticklabels=x.comparison+'  '+x.metric,
           xlabel='Recall difference (percentage points)',title='Validation · paired drive bootstrap 95% CI')
    for ext in ['png','pdf']:
        fig.savefig(out/('effects.'+ext),dpi=220)
    plt.close(fig)
    a=summary.loc[('budget','F1')]
    text=['# Experiment D Validation','',
          '주행 21개, 1,124장, Car 4,385개. Seed 42/123/2026. Validation에서 checkpoint와 임계값을 선택한 탐색 결과다.',
          '각 모델은 FP ≤ 899에서 TP를 최대화하는 가장 높은 임계값을 사용했다. scores 하한 .01, NMS .70, Car IoU .50, Van·DontCare IoU .50 무시. Pair는 GT IoU ≥ .30인 쌍의 동시 검출이다.',
          'summary.csv는 시드 평균과 표본 SD다. paired.csv는 임계값을 고정한 채 같은 주행의 세 시드를 함께 10,000회 복원 추출한 percentile 구간이다. 빈 분모는 제외했다. L2_vs_L0_std는 25px 경계로 나눈 Small L2 크기 분포에 표준화한 Small L2−L0다. 이 행의 표본 수는 Small L2 기준이다.',
          '효과와 구간은 Recall 계열에 계산했다. mAP와 지연시간은 시드 평균으로 판정한다. 임계값 재선택 및 추가 학습 변동은 구간에 포함되지 않는다.','',
          '|비교|Small L2 차이 %p|95% CI %p|LODO 최솟값 %p|mAP 차이 %p|지연 변화 %|FPPI 차이|실용 기준|',
          '|---|---:|---:|---:|---:|---:|---:|---|']
    for ref in ['F2','B2']:
        b=summary.loc[('budget',ref)]
        e=x[(x.metric=='small_L2')&(x.comparison=='F1-'+ref)].iloc[0]
        ap=a.mAP50_95_mean-b.mAP50_95_mean
        latency=a.ms_mean/b.ms_mean-1
        fp=a.FPPI_mean-b.FPPI_mean
        ok=e.estimate>=.02 and ap>=-.005 and latency<=.05 and abs(fp)<=.02 and e.loo_min>0
        status='충족' if ok else '미충족'
        text.append(f'|F1−{ref}|{100*e.estimate:+.2f}|[{100*e.lo:+.2f}, {100*e.hi:+.2f}]|{100*e.loo_min:+.2f}|{100*ap:+.2f}|{100*latency:+.2f}|{fp:+.4f}|{status}|')
    (out/'summary.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=ROOT/'experiments/d')
    report(parser.parse_args().base)
