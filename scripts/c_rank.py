"""Quality-targeted logistic rescoring with cross-drive cut transfer."""
from c_quality import (np,pd,OUT,GroupKFold,prepare,match_one_to_one,threshold,
                       LogisticRegression,expit,evaluate,time)


def supervised(frames,indices,scores=None):
    flags,quality,conf=[],[],[]
    for i in indices:
        _,b,gt,ig,x,*_=frames[i]
        s=expit(x[:,0]) if scores is None else scores[i]
        m=match_one_to_one(b,s,gt,ig)
        y=m['pred_label']
        flags.extend(y)
        quality.extend(m['pred_match_iou']*(y=='tp'))
        conf.extend(s)
    return np.array(flags),np.array(quality),np.array(conf)


def main():
    ids=pd.read_csv('configs/b2/manifest.csv',dtype={'image_id':str}).query("split=='val'").set_index('image_id')
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    meta=dict(tuple(meta[meta.image_id.isin(ids.index)].groupby('image_id')))
    splits=list(GroupKFold(3).split(ids,groups=ids.drive))
    rows,rank=[],[]
    for seed in [42,123,2026]:
        frames,_,_=prepare(seed,ids,meta)
        X=[f[4] for f in frames]
        for method in ['raw','TP','TPxIoU']:
            scores=[expit(x[:,0]) for x in X]
            folds=np.empty(len(ids),int)
            for k,(tr,te) in enumerate(splits):
                folds[te]=k
                y,q,s=supervised(frames,tr)
                mask=y!='ignore'
                ms=0
                if method!='raw':
                    a=np.concatenate([X[i] for i in tr])[mask]
                    target=q[mask] if method=='TPxIoU' else (y[mask]=='tp').astype(float)
                    reg=LogisticRegression(max_iter=500).fit(np.vstack([a,a]),
                        np.r_[np.ones(len(a)),np.zeros(len(a))],sample_weight=np.r_[target,1-target])
                    start=time.perf_counter()
                    fitted=[expit(x@reg.coef_[0]+reg.intercept_[0]) for x in X]
                    ms=1000*(time.perf_counter()-start)/len(X)
                    for i in te:
                        scores[i]=fitted[i]
                    y,_,s=supervised(frames,tr,fitted)
                    mask=y!='ignore'
                cut=threshold(s[mask],(y[mask]=='tp').astype(int),int(.8*len(tr)))
                for i in te:
                    drive,b,gt,ig,_,_,_,occ,h=frames[i]
                    sc=scores[i]
                    m=match_one_to_one(b,sc,gt,ig)
                    hit=np.r_[sc,-1.][m['gt_match_pred']]>=cut
                    small=(occ==2)&(h<40)
                    rows.append(dict(drive=drive,seed=seed,method=method,fold=k,cut=cut,ms=ms,
                                  gt=len(gt),tp=hit.sum(),fp=((sc>=cut)&(m['pred_label']=='fp')).sum(),
                                  small=small.sum(),stp=hit[small].sum()))
            rank.extend(evaluate(frames,scores,folds,seed,method)[0])
            print(seed,method,flush=True)
    df=pd.DataFrame(rows)
    table=df.groupby(['method','seed','fold']).agg(images=('drive','size'),cut=('cut','first'),
              ms=('ms','first'),gt=('gt','sum'),tp=('tp','sum'),fp=('fp','sum'),small=('small','sum'),stp=('stp','sum'))
    table.to_csv(OUT/'transfer.csv')
    pd.DataFrame(rank).to_csv(OUT/'ranking.csv',index=False)
    weights=np.random.default_rng(42).multinomial(21,[1/21]*21,size=10000)
    summary=[]
    for metric,num,den in [('Recall','tp','gt'),('SmallL2','stp','small'),('FPPI','fp','images')]:
        mat=df.assign(images=1).groupby(['drive','method'])[[num,den]].sum()
        denom=mat[den].unstack()['raw'].values
        for m in ['TP','TPxIoU']:
            v=mat[num].unstack()
            delta=(v[m]-v.raw).values
            valid=weights@denom>0
            rep=(weights[valid]@delta)/(weights[valid]@denom)
            loo=(delta.sum()-delta)/(denom.sum()-denom)
            summary.append(dict(metric=metric,method=m,drives=int((denom>0).sum()),valid=valid.sum(),
                delta=delta.sum()/denom.sum(),lo=np.quantile(rep,.025),hi=np.quantile(rep,.975),
                loo_min=loo.min(),loo_max=loo.max()))
    pd.DataFrame(summary).to_csv(OUT/'paired_val.csv',index=False)


if __name__=='__main__':
    main()
