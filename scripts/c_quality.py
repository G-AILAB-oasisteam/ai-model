"""Drive-held-out validation analysis. Only trusted B2 validation pickles are loaded."""
import sys
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, linear_sum_assignment
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.matching import iou_matrix, match_one_to_one
from src.evaluation.metrics import ap_101
from scripts.b2_stats import threshold

OUT = Path('docs/c')
BASE = Path('outputs/b2-backup/experiments/b2')
METHODS = ['raw','temperature','platt','isotonic','geometry','support']


def capacity(iou, cutoff):
    ok = iou >= cutoff
    i,j = linear_sum_assignment(-ok.astype(int))
    return int(ok[i,j].sum())


def features(box, score, pre, conf):
    # No GT, drive or class metadata enters the scorer.
    align = iou_matrix(box, pre)
    w = np.where(align >= .7, conf, 0.)
    wh = np.maximum(box[:,2:] - box[:,:2],1.)
    return np.column_stack([logit(np.clip(score,1e-7,1-1e-7)),np.log(wh),
                            np.log1p(w.sum(1)), (w*align).sum(1)/(1e-8+w.sum(1)),
                            np.log1p((align>=.7).sum(1))])


def fit_scores(train, y, test):
    z = train[:,0]
    t = minimize_scalar(lambda a: np.mean(np.logaddexp(0,z*a)-y*z*a),
                        bounds=(.01,20),method='bounded').x
    scores = {'raw':expit(test[:,0]), 'temperature':expit(test[:,0]*t),
              'isotonic':IsotonicRegression(out_of_bounds='clip').fit(z,y).predict(test[:,0])}
    for method,n in [('platt',1),('geometry',3),('support',6)]:
        lr = LogisticRegression(max_iter=500).fit(train[:,:n],y)
        if n==1 and lr.coef_[0,0]<=0:
            raise ValueError('Nonmonotonic Platt')
        scores[method] = lr.predict_proba(test[:,:n])[:,1]
    return scores


def prepare(seed, ids, meta):
    data = pickle.loads((BASE/f'b{seed}/predictions_val.pkl').read_bytes())
    assert set(data)==set(ids.index)
    frames, oracle, quality, latency = [], [], [], []
    for fid, row in ids.iterrows():
        p = data[fid]
        b,s,c,q = [p[k].astype(float) for k in ('car_boxes','car_conf','cand_boxes','cand_conf')]
        x = meta[fid]
        cols = ['x1','y1','x2','y2']
        g = x[x.type=='Car']
        gt = g[cols].values
        ig = x[x.type.isin(['Van','DontCare'])][cols].values
        start = time.perf_counter()
        feat = features(b,s,c,q)
        latency.append(1000*(time.perf_counter()-start))
        m = match_one_to_one(b,s,gt,ig)
        y = m['pred_label']
        iou = iou_matrix(b,gt).max(1,initial=0.)
        for name,box,score in [('pre',c,q),('pre01',c[q>=.01],q[q>=.01]),('post',b,s)]:
            mat = iou_matrix(box,gt)
            low = mat[score<.25].max(0,initial=0)
            high = mat[score>=.25].max(0,initial=0)
            oracle.append(dict(stage=name,gt=len(gt),boxes=len(box),cap50=capacity(mat,.5),
                            cap75=capacity(mat,.75),cap25=capacity(mat[score>=.25],.5),
                            low70=((low>=.7)&(high<.5)).sum()))
        for j,k in enumerate(m['gt_match_pred']):
            a = g.iloc[j]
            quality.append(dict(height=a.bbox_h,occ=int(a.occlusion),trunc=a.truncation,
                                score=s[k] if k>=0 else np.nan,iou=m['gt_match_iou'][j]))
        frames.append((row.drive,b,gt,ig,feat,y,iou,g.occlusion.values,g.bbox_h.values))
    o = pd.DataFrame(oracle).groupby('stage').sum().reset_index()
    o['seed'] = seed
    o['feature_ms_mean'] = np.mean(latency)
    return frames,o,pd.DataFrame(quality)


def curve(score,y,n):
    order = np.argsort(-score,kind='stable')
    end = np.r_[np.diff(score[order])!=0,True]
    tp = y[order].cumsum()[end]
    count = np.arange(1,len(score)+1)[end]
    return tp/n,tp/count,count-tp,score[order][end]


def evaluate(frames,scores,folds,seed,method):
    rows, curves, bins = [],[],[]
    for fold in range(3):
        selected = np.flatnonzero(folds==fold)
        n = sum(len(frames[i][2]) for i in selected)
        aps = []
        for level in range(10):
            ss,yy,attrib,pairs = [],[],[],[]
            for i in selected:
                _,b,gt,ig,_,_,_,occ,h = frames[i]
                s = scores[i]
                # Stable raw-score tie break within an image.
                order = np.argsort(-s,kind='stable')
                m = match_one_to_one(b[order],-np.arange(len(s)),gt,ig,(50+level*5)/100)
                labels = m['pred_label']
                ss.extend(s[order][labels!='ignore'])
                yy.extend(labels[labels!='ignore']=='tp')
                if not level:
                    idx = m['gt_match_pred']
                    hit = np.r_[s[order],-1.][idx]
                    attrib.extend(zip(occ,h,hit))
                    a,z = np.where(np.triu(iou_matrix(gt,gt)>=.3,1))
                    pairs.extend(np.minimum(hit[a],hit[z]))
            s,y = np.asarray(ss),np.asarray(yy,int)
            r,p,fp,cuts = curve(s,y,n)
            aps.append(ap_101(r,p))
            if level: continue
            # Same empirical FROC ceiling, not a deployable threshold.
            cut = threshold(s,y,int(.8*len(selected)))
            occ,h,hit = np.array(attrib).T
            rec = hit>=cut
            info = dict(seed=seed,fold=fold,method=method)
            row = dict(**info,images=len(selected),gt=n,TP=rec.sum(),FP=((s>=cut)&(y==0)).sum(),
                       pairs=len(pairs),both=(np.array(pairs)>=cut).sum(),brier=np.mean((s-y)**2))
            for name,mask in [(f'L{i}',occ==i) for i in range(4)]+[('small',(occ==2)&(h<40))]:
                row[name]=mask.sum()
                row[name+'TP']=rec[mask].sum()
            for j in range(10):
                mask = np.minimum((10*s).astype(int),9)==j
                if mask.any():
                    bins.append(dict(**info,bin=j,count=mask.sum(),score=s[mask].sum(),tp=y[mask].sum()))
            curves.append((r,p,fp/len(selected)))
        rows.append(dict(**row,AP50=aps[0],AP75=aps[5],mAP=np.mean(aps)))
    return rows,curves,bins


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    ids = pd.read_csv('configs/b2/manifest.csv',dtype={'image_id':str}).query("split=='val'").set_index('image_id')
    assert len(ids)==1124 and ids.cars.sum()==4385
    meta = pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    meta = dict(tuple(meta[meta.image_id.isin(ids.index)].groupby('image_id')))
    folds = np.zeros(len(ids),int)
    for k,(_,te) in enumerate(GroupKFold(3).split(ids,groups=ids.drive)):
        folds[te]=k
    rows, bins, oracles, corr, groups, dist = [],[],[],[],[],[]
    fig,axes = plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for seed in (42,123,2026):
        frames,o,gt = prepare(seed,ids,meta)
        oracles.append(o)
        for col,series in [('height',pd.cut(gt.height,[0,25,40,70,np.inf],right=False)),
                           ('occ',gt.occ),('trunc',pd.cut(gt.trunc,[-1,0,.15,.3,.5,1]))]:
            for key,d in gt.groupby(series,observed=True):
                groups.append(dict(seed=seed,variable=col,group=str(key),gt=len(d),matched=d.score.count(),
                                   mean=d.score.mean(),median=d.score.median(),below25=(d.score<.25).sum()))
        X,Y,I = [np.concatenate([f[j] for f in frames]) for j in [4,5,6]]
        for label in ('tp','fp','all'):
            use = Y==label if label!='all' else Y!='ignore'
            a = pd.Series(expit(X[use,0]))
            b = pd.Series(I[use])
            dist.append(dict(seed=seed,label=label,n=len(a),q10=a.quantile(.1),median=a.median(),q90=a.quantile(.9),
                             pearson=a.corr(b),spearman=a.corr(b,method='spearman')))
        for col in ['height','occ','trunc','iou']:
            corr.append(dict(seed=seed,variable=col,pearson=gt.score.corr(gt[col]),
                             spearman=gt.score.corr(gt[col],method='spearman')))
        ff = np.repeat(folds,[len(f[1]) for f in frames])
        pred = {m:np.empty(len(Y)) for m in METHODS}
        for k in range(3):
            train = (ff!=k)&(Y!='ignore')
            for m,v in fit_scores(X[train],(Y[train]=='tp').astype(int),X[ff==k]).items():
                pred[m][ff==k]=v
        for j,(m,v) in enumerate(pred.items()):
            print(seed,m,flush=True)
            pieces = np.split(v,np.cumsum([len(f[1]) for f in frames])[:-1])
            a,curves,b = evaluate(frames,pieces,folds,seed,m)
            rows.extend(a)
            bins.extend(b)
            for k,(r,p,fp) in enumerate(curves):
                for ax,x,y in [(axes[1],r,p),(axes[2],fp,r)]:
                    ax.plot(x,y,color=f'C{j}',lw=.7,alpha=.5,label=m if seed==42 and not k else None)
    df = pd.DataFrame(rows)
    cal = pd.DataFrame(bins).groupby(['method','seed','bin']).sum().drop(columns='fold').reset_index()
    summary = []
    for (m,seed),d in df.groupby(['method','seed']):
        t = d.sum(numeric_only=True)
        z = cal[(cal.method==m)&(cal.seed==seed)]
        summary.append(dict(method=m,seed=seed,recall=t.TP/t['gt'],precision=t.TP/(t.TP+t.FP),
            F1=2*t.TP/(t['gt']+t.TP+t.FP),FPPI=t.FP/t.images,pair=t.both/t.pairs,
            ECE=(z.tp-z.score).abs().sum()/z['count'].sum(),
            **{s:t[s+'TP']/t[s] for s in ['L0','L1','L2','L3','small']},
            **d[['AP50','AP75','mAP','brier']].mean().to_dict()))
    for m,d in cal.groupby('method'):
        z=d.groupby('bin').sum()
        axes[0].plot(z.score/z['count'],z.tp/z['count'],marker='.',label=m,color=f'C{METHODS.index(m)}')
    axes[0].plot([0,1],[0,1],'k--')
    axes[0].legend(fontsize=8)
    axes[2].set_xlim(0,2)
    for ax,(x,y) in zip(axes,[('Confidence','TP fraction'),('Recall','Precision'),('FP/image','Recall')]):
        ax.set(xlabel=x,ylabel=y)
        ax.grid(alpha=.2)
    for ext in ['pdf','png']:
        fig.savefig(OUT/('validation.'+ext),dpi=180)
    for file,data in dict(quality=summary,folds=df,oracle=pd.concat(oracles),bins=cal,groups=groups,
                          correlations=corr,distribution=dist).items():
        pd.DataFrame(data).to_csv(OUT/(file+'.csv'),index=False)


if __name__=='__main__':
    main()
