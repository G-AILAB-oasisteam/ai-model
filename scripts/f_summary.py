"""Summarize paired GT descriptors. No per-object records published."""
import numpy as np
import pandas as pd


def main():
    records = []
    for seed in (42,123,2026):
        features,states = [pd.read_csv(f'outputs/f/{k}_{seed}.csv') for k in ('features','state')]
        tab = features.merge(states,on=['fid','j','drive'],validate='one_to_one')
        assert len(tab)==400 and tab.tiny.sum()==82
        records.append(tab)
    df = pd.concat(records)
    df['gap'] = df.teacher-df.student
    df['change'] = df.state.map(dict(teacher=1,student=-1,both=0,neither=0))
    df['gain'] = df.cos-df.naive
    parts = []
    for key in ('tiny','state','edge_valid','seed'):
        out = df.groupby(key).agg(n=('seed','size'),valid=('valid','sum'),edge=('edge_valid','sum'),
              aligned=('cos','mean'),naive=('naive','mean'),paired=('gap','count'),
              student=('student','mean'),teacher=('teacher','mean'),delta=('change','mean'))
        parts.append(out.assign(group=key,value=out.index))
    report = pd.concat(parts,ignore_index=True)
    report.to_csv('docs/f/features.csv',index=False)
    print(report.to_string())
    weights = np.random.default_rng(39).multinomial(21,np.ones(21)/21,10000)
    rows = []
    for col in ('gap','change','gain'):
        x,n = df.groupby('drive')[col].agg(['sum','count']).reindex(range(21),fill_value=0).values.T
        den = weights@n
        delta = (weights@x)[den>0]/den[den>0]
        lo,hi = np.quantile(delta,[.025,.975])
        rows.append(dict(metric=col,n=int(n.sum()),drives=int((n>0).sum()),mean=x.sum()/n.sum(),
                         low=lo,high=hi,resamples=len(delta)))
    pd.DataFrame(rows).to_csv('docs/f/ci.csv',index=False)


if __name__=='__main__':
    main()
