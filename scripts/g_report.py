"""Generate only aggregated G results. No access to original Test or annotations."""
import itertools,json,re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.g_backup import DEST,BASE,SEEDS,names,verify
from scripts.g_eval import RATES

OUT=Path('docs/g/results')


def compare(new,ref,n=10000):
    """Paired bootstrap conditional on frozen checkpoints/cuts; same drive multiplicities."""
    assert new.index.equals(ref.index) and len(new)%21==0
    seeds=len(new)//21
    rng=np.random.default_rng(41)
    drives=rng.multinomial(21,np.ones(21)/21,n)
    sw=rng.multinomial(seeds,np.ones(seeds)/seeds,n)
    rows=[]
    for key,(a,b) in RATES.items():
        if key=="IoU":  # conditional TP populations differ between models
            continue
        def mat(df,col):
            return df[col].to_numpy(float).reshape(seeds,21)
        den=mat(ref,b)
        assert np.array_equal(den,mat(new,b)) and np.all(den==den[:1])
        count=den[0]
        if not count.sum():
            continue
        diff=mat(new,a)-mat(ref,a)
        x=diff.mean(0)
        total=count.sum()
        ds=drives@count
        good=ds>0
        sim=(drives@x)[good]/ds[good]
        cross=((drives@diff.T)*sw).sum(1)[good]/seeds/ds[good]
        keep=total>count
        leave=(x.sum()-x[keep])/(total-count[keep])
        by_seed=diff.sum(1)/total
        omit=(by_seed.sum()-by_seed)/(seeds-1) if seeds>1 else np.array([np.nan])
        lo,hi=np.quantile(sim,[.025,.975])
        cl,ch=np.quantile(cross,[.025,.975])
        p=np.nan
        if key in ('Pair','L2'):
            v=x[count>0]
            assert len(v)<=16
            signs=np.array(list(itertools.product([-1,1],repeat=len(v))))
            p=(np.abs(signs@v)>=abs(v.sum())-1e-9).mean()
        rows.append(dict(metric=key,delta=x.sum()/total,low=lo,high=hi,valid=len(sim),
                         cross_low=cl,cross_high=ch,drives=int((count>0).sum()),n=int(total),
                         max_share=count.max()/total,loo_min=leave.min(),loo_max=leave.max(),
                         seed_min=by_seed.min(),seed_max=by_seed.max(),omit_seed_min=omit.min(),p=p))
    t=pd.DataFrame(rows)
    ix=t.p.dropna().sort_values().index
    t.loc[ix,'holm']=np.maximum.accumulate(t.loc[ix,'p'].values*np.arange(len(ix),0,-1)).clip(0,1)
    return t


def family(name):
    if '_' in name:
        seed,size=name[1:].split('_')
        return 'B2_'+size,int(seed)
    x,s=re.fullmatch('([a-z]+)([0-9]+)',name).groups()
    return x,int(s)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    root=DEST/BASE
    (OUT/'backup.json').write_text(json.dumps(verify(DEST),indent=2)+'\n')
    speeds=[json.loads((root/f'speed_{s}_{z}.json').read_text()) for s in SEEDS for z in (640,800,960)]
    pd.DataFrame(speeds).to_csv(OUT/'speed.csv',index=False)
    tables,logs,curves,groups=[],[],[],[]
    for name in names(root):
        group,seed=family(name)
        def load(filename):
            return pd.read_csv(root/name/filename).assign(family=group,seed=seed)
        tables.append(load('metrics.csv'))
        groups.append(load('drives.csv'))
        curves.append(load('froc.csv'))
        if '_' not in name:
            log=load('results.csv')
            logs.append(dict(model=name,epochs=int(log.epoch.max()),seconds=log.time.max(),
                             max_val_map=log['metrics/mAP50-95(B)'].max()))
    df=pd.concat(tables,ignore_index=True)
    df.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(logs).to_csv(OUT/'training.csv',index=False)
    curves=pd.concat(curves)
    curves.to_csv(OUT/'froc.csv',index=False)
    by=pd.concat(groups)
    by.to_csv(OUT/'drives.csv',index=False)
    allval=df[df.group=='all']
    fields=[*RATES,'precision','F1','AP50','AP75','mAP','R40_easy','R40_moderate','R40_hard']
    summary=allval.groupby(['family','mode'])[fields].agg(['mean','std'])
    summary.columns=['_'.join(k) for k in summary.columns]
    summary.to_csv(OUT/'summary.csv')
    items=[]
    for x,y in [('base','B2_640'),('base','B2_800'),('pair','control'),('direct','control'),
                ('pairfull','base'),('directfull','base')]:
        if x not in set(by.family):
            continue
        for mode in ('fixed','equal'):
            def one(g):
                return by[(by['mode']==mode)&(by.family==g)].set_index(['seed','drive']).sort_index()
            a=one(x)
            b=one(y).loc[a.index]
            items.append(compare(a,b).assign(candidate=x,reference=y,mode=mode))
    pd.concat(items).to_csv(OUT/'paired.csv',index=False)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for name,part in curves.groupby('family'):
        t=part.groupby('budget').recall.mean()
        bx.plot(t.index,t*100,label=name)
    bx.set(xlabel='FPPI budget',ylabel='Overall recall (%)',title='Validation FROC',xlim=(0,1.5))
    bx.legend(fontsize=7)
    for i,(name,t) in enumerate(allval[allval['mode']=='fixed'].groupby('family')):
        ax.scatter([i]*len(t),t.Pair*100,color='#137078')
        ax.plot(i,t.Pair.mean()*100,'_',ms=21,color='black')
    ax.set_xticks(range(allval.family.nunique()),sorted(allval.family.unique()),rotation=35)
    ax.set(ylabel='Both detected (%)',title='Pair recall at transferred thresholds')
    fig.savefig(OUT/'pair.png',dpi=220)
    fig.savefig(OUT/'pair.pdf')


if __name__=='__main__':
    main()
