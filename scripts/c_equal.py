"""Compare validation rankings at the same integer FP count, never tune Test."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.c_quality import prepare, fit_scores, iou_matrix, match_one_to_one, OUT


def select(score, raw, fp, budget):
    """Prefix before the first unaffordable FP. Break ties without labels."""
    if budget < 0:
        raise ValueError('budget')
    order = np.lexsort((np.arange(len(score)), -raw, -score))
    mask = np.zeros(len(order), dtype=bool)
    mask[order] = np.cumsum(fp[order]) <= budget
    if fp[mask].sum() != budget:
        raise ValueError('unreachable FP count')
    return mask


def measure(frames, scores, indices, budget):
    lengths = [len(frames[i][1]) for i in indices]
    labels, mapped, base = [], [], []
    for i, sc in zip(indices, np.split(scores, np.cumsum(lengths)[:-1])):
        _, boxes, gt, ignore, feat, *_ = frames[i]
        raw = expit(feat[:,0])
        order = np.lexsort((np.arange(len(sc)), -raw, -sc))
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        m = match_one_to_one(boxes, -ranks, gt, ignore)
        base.extend(raw)
        labels.extend(m['pred_label'])
        mapped.append(m['gt_match_pred'])
    fp = np.array(labels)=='fp'
    chosen = select(scores, np.array(base), fp, budget)
    rows = []
    for i, match, kept, false in zip(indices, mapped, np.split(chosen,np.cumsum(lengths)[:-1]),
                                     np.split(fp,np.cumsum(lengths)[:-1])):
        drive,_,gt,_,_,_,_,occ,h = frames[i]
        hit = np.r_[kept,False][match]
        small = (occ==2)&(h<40)
        a,b = np.where(np.triu(iou_matrix(gt,gt)>=.3,1))
        rows.append(dict(drive=drive,images=1,gt=len(hit),tp=hit.sum(),fp=(false&kept).sum(),
                         L2=(occ==2).sum(),l2tp=hit[occ==2].sum(),small=small.sum(),
                         stp=hit[small].sum(),pairs=len(a),both=(hit[a]&hit[b]).sum()))
    assert sum(x['tp'] for x in rows)==(chosen & (np.array(labels)=='tp')).sum()
    return pd.DataFrame(rows).groupby('drive').sum()


def main():
    ids = pd.read_csv('configs/b2/manifest.csv',dtype={'image_id':str}).query("split=='val'").set_index('image_id')
    assert len(ids)==1124 and ids.drive.nunique()==21
    meta = pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    grouped = dict(tuple(meta[meta.image_id.isin(ids.index)].groupby('image_id')))
    results = []
    for seed in [42,123,2026]:
        f,_,_ = prepare(seed,ids,grouped)
        target = []
        for _,b,g,ig,x,*_ in f:
            m = match_one_to_one(b,x[:,0],g,ig)
            target.append(m['pred_match_iou']*(m['pred_label']=='tp'))
        for fold,(tr,te) in enumerate(GroupKFold(3).split(ids,groups=ids.drive)):
            labels = np.concatenate([f[i][5] for i in tr])
            valid = labels!='ignore'
            x = np.concatenate([f[i][4] for i in tr])[valid]
            z = np.concatenate([f[i][4] for i in te])
            scores = fit_scores(x,(labels[valid]=='tp').astype(int),z)
            q = np.concatenate([target[i] for i in tr])[valid]
            model = LogisticRegression(max_iter=500).fit(np.vstack([x,x]),
                np.r_[np.ones(len(q)),np.zeros(len(q))],sample_weight=np.r_[q,1-q])
            scores['quality'] = model.predict_proba(z)[:,1]
            scores['oracle_max_iou'] = np.concatenate([f[i][6] for i in te])
            for name,s in scores.items():
                t = measure(f,s,te,int(.8*len(te)))
                results.append(t.assign(seed=seed,fold=fold,method=name).reset_index())
        print(seed, flush=True)
    data = pd.concat(results)
    cols = ['images','gt','tp','fp','L2','l2tp','small','stp','pairs','both']
    seeds = data.groupby(['method','seed'])[cols].sum()
    assert (seeds.fp==899).all() and (seeds['gt']==4385).all()
    seeds.to_csv(OUT/'equal_counts.csv')
    weights = np.random.default_rng(42).multinomial(21,[1/21]*21,size=10000)
    estimates = []
    for metric,num,den in [('Recall','tp','gt'),('L2','l2tp','L2'),('SmallL2','stp','small'),('Pair','both','pairs')]:
        drive = data.groupby(['drive','method'])[cols].sum()
        denoms = drive[den].unstack().raw.values
        count = drive[num].unstack()
        valid = weights@denoms>0
        for name in count:
            vals = seeds.loc[name,num]/seeds.loc[name,den]
            delta = (count[name]-count.raw).values
            reps = (weights[valid]@delta)/(weights[valid]@denoms)
            estimates.append(dict(method=name,metric=metric,mean=vals.mean(),sd=vals.std(),
                effect=delta.sum()/denoms.sum(),lo=np.quantile(reps,.025),hi=np.quantile(reps,.975),
                valid=valid.sum(),drives=(denoms>0).sum()))
    pd.DataFrame(estimates).to_csv(OUT/'equal_summary.csv',index=False)


if __name__=='__main__':
    main()
