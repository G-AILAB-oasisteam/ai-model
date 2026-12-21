"""Cross-fitted Validation analysis. Read only trusted local caches."""
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.e_infer import OUT, SEEDS, SIZES
from scripts.d_eval import targets, threshold, match_one_to_one, pr_curve_and_ap

DOC = Path('docs/e')
A = {5,8,3,9,11,13,19}
B = {7,2,12,14,15,17}
GROUPS = (A, B, set(range(21))-A-B)
RATES = {'recall':('TP','GT'), 'FPPI':('FP','images'), 'pair':('both','pairs'),
         **{k:(k+'_hit',k+'_n') for k in ('tiny_L2','mid_L2','small_L2')}}


def rates(t):
    return {k:t[a]/t[b] for k,(a,b) in RATES.items()}


def evaluate(pred, frames, seed, size):
    if set(pred) != {r[0] for r in frames}:
        raise ValueError('Validation IDs')
    scores, flags = [[] for _ in range(10)], [[] for _ in range(10)]
    hits = []
    for fid,d,g,ig,sets,pairs in frames:
        p = pred[fid]
        s = np.asarray(p['car_conf'],float)
        boxes = np.asarray(p['car_boxes'],float)
        assert boxes.shape == (len(s),4) and np.isfinite(boxes).all() and ((s>=0)&(s<=1)).all()
        for j in range(10):
            m = match_one_to_one(boxes,s,g,ig,(50+5*j)/100)
            y = m['pred_label']
            scores[j].extend(s[y!='ignore'])
            flags[j].extend(y[y!='ignore']=='tp')
            if j == 0:
                hits.append((d,np.r_[s,-1][m['gt_match_pred']],s[y=='fp'],sets,pairs))
    ap = [pr_curve_and_ap(a,b,4385)[2] for a,b in zip(scores,flags)]
    rows, folds = [], []
    for i,test in enumerate(GROUPS):
        cal = GROUPS[(i+1)%3]
        sel = GROUPS[(i+2)%3]
        tp = np.concatenate([h[h>=0] for d,h,*_ in hits if d in cal])
        fp = np.concatenate([f for d,h,f,*_ in hits if d in cal])
        n = sum(r[0] in cal for r in hits)
        cut = threshold(np.r_[tp,fp],np.r_[np.ones(len(tp)),np.zeros(len(fp))],int(.8*n))
        counts = []
        for d,h,f,sets,(a,b) in hits:
            if d in cal:
                continue
            hit = h>=cut
            row = dict(drive=d,images=1,GT=len(h),TP=hit.sum(),FP=(f>=cut).sum(),
                       both=(hit[a]&hit[b]).sum(),pairs=len(a))
            for k in ('tiny_L2','mid_L2','small_L2'):
                row[k+'_n'] = sets[k].sum()
                row[k+'_hit'] = hit[sets[k]].sum()
            counts.append(row)
        tab = pd.DataFrame(counts).groupby('drive').sum()
        rows.append(tab.loc[sorted(test)].assign(fold=i,seed=seed,size_px=size).reset_index())
        folds.append(dict(fold=i,seed=seed,size_px=size,cut=cut,cal_n=n,cal_FP=(fp>=cut).sum(),
                          select_small=rates(tab.loc[sorted(sel)].sum())['small_L2'],
                          **rates(tab.loc[sorted(test)].sum())))
    df = pd.concat(rows)
    return df, folds, dict(seed=seed,size_px=size,AP50=ap[0],mAP=np.mean(ap),**rates(df.sum()))


def choose(folds):
    return folds.groupby(['fold','size_px']).select_small.mean().unstack().idxmax(axis=1)


def paired(df):
    rng = np.random.default_rng(38)
    w = rng.multinomial(21,np.ones(21)/21,10000)
    out = []
    for size in (800,960,'selected'):
        for metric,(a,b) in RATES.items():
            def counts(k):
                return df[df.size_px==k].groupby('drive')[[a,b]].mean().to_numpy().T
            x,n = counts(640)
            y,m = counts(size)
            assert np.array_equal(n,m) and len(n)==21
            den = w@n
            delta = ((w@(y-x))[den>0]/den[den>0])
            loo = ((y-x).sum()-(y-x))/(n.sum()-n)
            lo,hi = np.quantile(delta,[.025,.975])
            out.append(dict(size_px=size,metric=metric,delta=(y-x).sum()/n.sum(),
                            low=lo,high=hi,valid=len(delta),loo_min=loo.min(),loo_max=loo.max()))
    return pd.DataFrame(out)


def main():
    frames = targets()
    drives, folds, metrics = [], [], []
    for seed in SEEDS:
        for size in SIZES:
            path = OUT/f'{seed}_{size}.pkl'
            d,f,m = evaluate(pickle.loads(path.read_bytes()),frames,seed,size)
            drives.append(d)
            folds.extend(f)
            metrics.append(dict(**m,**json.loads(path.with_suffix('.json').read_text())))
    df = pd.concat(drives)
    table = pd.DataFrame(folds)
    selected = choose(table)
    table['chosen'] = table.fold.map(selected)==table.size_px
    policy = df[df.fold.map(selected)==df.size_px].assign(size_px='selected')
    for seed,t in policy.groupby('seed'):
        metrics.append(dict(seed=seed,size_px='selected',**rates(t.sum(numeric_only=True))))
    df = pd.concat([df,policy])
    result = pd.DataFrame(metrics)
    summary = result.groupby('size_px',sort=False)[[*RATES,'AP50','mAP','parameters','gflops']].agg(['mean','std'])
    summary.columns = ['_'.join(k) for k in summary.columns]
    for name,tab in [('summary',summary.reset_index()),('drives',df),('folds',table),
                     ('metrics',result),('paired',paired(df))]:
        tab.to_csv(DOC/(name+'.csv'),index=False)
    print(summary.T)


if __name__ == '__main__':
    main()
