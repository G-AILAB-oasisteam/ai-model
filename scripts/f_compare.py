"""Paired Validation replay, fixed transferred cuts and retrospective equal-FP FROC."""
import pickle
import numpy as np
import pandas as pd
from scripts.e_eval import GROUPS, targets, match_one_to_one, OUT, SEEDS


def equal_cut(fp,n):
    v = np.sort(fp)[::-1]
    if not 0<n<len(v) or v[n-1]==v[n]:
        raise ValueError('Cannot realize exact FP count without splitting ties')
    return np.nextafter(v[n],np.inf)


def states(s,t):
    return dict(both=int((s&t).sum()),teacher=int((~s&t).sum()),
                student=int((s&~t).sum()),neither=int((~s&~t).sum()))


def main():
    frames = targets()
    folds = pd.read_csv('docs/e/folds.csv').set_index(['seed','size_px','fold'])
    ref = pd.read_csv('docs/e/metrics.csv').set_index(['seed','size_px'])
    result,clusters = [],[]
    for seed in SEEDS:
        objects,pairs = [],[]
        for k in (640,800):
            pred = pickle.loads((OUT/f'{seed}_{k}.pkl').read_bytes())
            assert set(pred)=={r[0] for r in frames}
            rows,fp,links = [],[],[]
            for fid,d,g,ig,m,(a,b) in frames:
                p = pred[fid]
                scores = p['car_conf'].astype(float)
                z = match_one_to_one(p['car_boxes'],scores,g,ig)
                f = next(i for i,x in enumerate(GROUPS) if d in x)
                c = folds.at[(seed,k,f),'cut']
                fp.extend((float(v),c) for v in scores[z['fp_idx']])
                links.extend(zip(len(rows)+a,len(rows)+b))
                for j,index in enumerate(z['gt_match_pred']):
                    rows.append(dict(fid=fid,j=j,drive=d,score=scores[index] if index>=0 else -1,
                                     iou=z['gt_match_iou'][j],cut=c,**{key:v[j] for key,v in m.items()}))
            df = pd.DataFrame(rows)
            v,u = np.array(fp).T
            df['transfer'] = df.score>=df.cut
            cut = equal_cut(v,899)
            df['equal'] = df.score>=cut
            assert (v>=cut).sum()==899
            assert np.isclose((v>=u).sum()/1124,ref.at[(seed,str(k)),'FPPI'])
            assert np.isclose(df.transfer.mean(),ref.at[(seed,str(k)),'recall'])
            objects.append(df)
            pairs.append(np.array(links))
        s,t = objects
        assert s[['fid','j']].equals(t[['fid','j']]) and np.array_equal(*pairs)
        a,b = pairs[0].T
        for mode in ('transfer','equal'):
            for name in ('all','L2','tiny_L2','mid_L2','small_L2','pair'):
                mask = np.ones(len(s),bool) if name=='all' else s.get(name)
                if name=='pair':
                    x,y = [r[mode].values[a]&r[mode].values[b] for r in objects]
                    if mode=='equal':
                        clusters.append(pd.DataFrame(dict(drive=s.drive.values[a],
                                             delta=y.astype(int)-x.astype(int))))
                    extra = {}
                else:
                    x,y = [r[mode].values[mask] for r in objects]
                    common = mask&s[mode]&t[mode]
                    extra = dict(iou_s=s.iou[common].mean(),iou_t=t.iou[common].mean())
                result.append(dict(seed=seed,mode=mode,group=name,n=len(x),
                                   recall_s=x.mean(),recall_t=y.mean(),**states(x,y),**extra))
        mask = s.small_L2
        local = s.loc[mask,['fid','j','drive']].copy()
        local['state'] = np.select([s.equal[mask]&t.equal[mask],s.equal[mask],t.equal[mask]],
                                   ['both','student','teacher'],'neither')
        local.to_csv(f'outputs/f/state_{seed}.csv',index=False)
    counts = pd.concat(clusters).groupby('drive').delta.agg(['sum','count']).reindex(range(21),fill_value=0)
    w = np.random.default_rng(39).multinomial(21,np.ones(21)/21,10000)
    x,n = (w@counts.values).T
    lo,hi = np.quantile(x[n>0]/n[n>0],[.025,.975])
    pd.DataFrame([dict(delta=counts['sum'].sum()/counts['count'].sum(),drives=(counts['count']>0).sum(),
                       low=lo,high=hi,valid=(n>0).sum())]).to_csv('docs/f/pair_ci.csv',index=False)
    tab = pd.DataFrame(result)
    tab.to_csv('docs/f/paired.csv',index=False)
    print(tab.groupby(['mode','group']).mean().drop(columns=['seed','n']).to_string())


if __name__=='__main__':
    main()
