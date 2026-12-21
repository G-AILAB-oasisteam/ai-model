"""Compare isolated CPU replays with the published aggregates, excluding timings."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def compare(root):
    ref=Path('docs/c')
    got=root/'docs/c'
    assert (got/'audit.json').read_bytes()==(ref/'audit.json').read_bytes()
    for p in sorted(ref.glob('*.csv')):
        observed,expected=[pd.read_csv(path) for path in (got/p.name,p)]
        assert observed.columns.equals(expected.columns)
        ignore=observed.columns.intersection(['ms','cpu_ms','feature_ms_mean'])
        pd.testing.assert_frame_equal(observed.drop(columns=ignore),expected.drop(columns=ignore),
                                      rtol=1e-7,atol=1e-9)
        print(p.name,len(observed),'OK')


def summary():
    base=Path('docs/c')
    rows=[]
    for name in ['ranking','direction']:
        data=pd.read_csv(base/(name+'.csv'))
        for (m,s),d in data.groupby(['method','seed']):
            t=d.sum(numeric_only=True)
            assert len(d)==3 and t['gt']==4385 and t.small==400
            rows.append(dict(run=name,method=m,seed=s,recall=t.TP/t['gt'],L2=t.L2TP/t.L2,
                             SmallL2=t.smallTP/t.small,Pair=t.both/t.pairs,FPPI=t.FP/t.images,
                             AP50=d.AP50.mean(),AP75=d.AP75.mean(),mAP=d.mAP.mean()))
    q=pd.DataFrame(rows)
    assert q.groupby(['run','method']).seed.nunique().eq(3).all()
    grouped=q.drop(columns='seed').groupby(['run','method']).agg(['mean','std'])
    grouped.columns=['_'.join(x) for x in grouped.columns]
    assert np.isfinite(grouped.values).all()
    grouped.to_csv(base/'seed_summary.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--compare',type=Path)
    args=parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        summary()
