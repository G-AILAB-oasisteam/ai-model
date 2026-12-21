"""Audit individual pair outcomes from trusted G backup without score refitting."""
from scripts.g_report import DEST,BASE,SEEDS,OUT
from scripts.g_eval import targets,match_one_to_one,iou_matrix
from pathlib import Path
import pickle
import pandas as pd
import numpy as np


def main():
    frames=targets()
    data=[]
    for seed in SEEDS:
        arms=['base','pairfull']
        pred={k:pickle.loads((DEST/BASE/(k+str(seed))/'predictions_val.pkl').read_bytes()) for k in arms}
        for mode in ['fixed','equal']:
            thresholds={}
            for arm in arms:
                t=pd.read_csv(DEST/BASE/(arm+str(seed))/'metrics.csv',converters={'cut':float})
                thresholds[arm]=t[(t.group=='all')&(t['mode']==mode)].iloc[0].cut
            for fid,d,g,ig,sets,(a,b) in frames:
                if not len(a):
                    continue
                ok=[]
                for arm in arms:
                    p=pred[arm][fid]
                    s=p['car_conf'].astype(float)
                    idx=match_one_to_one(p['car_boxes'],s,g,ig)['gt_match_pred']
                    ok.append(np.r_[s,-1.][idx]>=thresholds[arm])
                for i,j in zip(a,b):
                    prev,curr=[int(o[[i,j]].sum()) for o in ok]
                    data.append(dict(seed=seed,mode=mode,drive=d,prev=prev,curr=curr,
                        high=iou_matrix(g[i:i+1],g[j:j+1])[0,0]>=.5,
                        L2=sets['L2'][[i,j]].any(),small=sets['small_L2'][[i,j]].any(),n=1))
    df=pd.DataFrame(data)
    df.groupby(['seed','mode','drive','high','L2','small','prev','curr']).n.sum().to_csv(OUT/'transitions.csv')
    ref=pd.read_csv(OUT/'metrics.csv')
    for mode,t in df.groupby('mode'):
        assert len(t)==564*3
        for k,arm in [('prev','base'),('curr','pairfull')]:
            r=ref[(ref.family==arm)&(ref.group=='all')&(ref['mode']==mode)]
            assert (t[k]==2).sum()==r.both.sum() and (t[k]==1).sum()==r.single.sum()
        print(mode,pd.crosstab(t.prev,t.curr))
        for key in ['high','L2','small']:
            print(key,t.groupby(key)[['prev','curr']].agg(lambda x:(x==2).mean()).round(4))


if __name__=='__main__':
    main()
