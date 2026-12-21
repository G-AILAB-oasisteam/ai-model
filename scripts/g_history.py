"""Isolated cache integrity replay; does not select G models."""
from pathlib import Path
import tempfile
import json
import pandas as pd
import numpy as np
from scripts import c_audit
from scripts.b2_launch import sha


def main():
    for name in ('e/cache.sha256','e/results.sha256','f/results.sha256'):
        for line in Path('docs',name).read_text().splitlines():
            digest,item=line.split(maxsplit=1)
            assert sha(Path(item))==digest
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        (out/'docs/c').mkdir(parents=True)
        for p in ('configs','data','yolo11n.pt'):
            (out/p).symlink_to(Path(p).resolve())
        c_audit.ROOT=out
        c_audit.main()
        assert json.loads((out/'docs/c/audit.json').read_text())==json.loads(Path('docs/c/audit.json').read_text())
    # Recompute equal FP results directly; no writes to F.
    rows=[]
    from scripts.e_eval import targets,match_one_to_one
    from scripts.f_compare import equal_cut
    import pickle
    frames=targets()
    for seed in (42,123,2026):
        for size in (640,800):
            pred=pickle.loads(Path(f'outputs/e/{seed}_{size}.pkl').read_bytes())
            scores,fp=[],[]
            for fid,d,g,ig,m,ab in frames:
                p=pred[fid]
                s=p['car_conf'].astype(float)
                z=match_one_to_one(p['car_boxes'],s,g,ig)
                scores.append((np.r_[s,-1][z['gt_match_pred']],m,ab))
                fp.extend(s[z['fp_idx']])
            c=equal_cut(fp,899)
            for label in ('all','L2','small_L2','tiny_L2','pair'):
                k=[]
                for h,m,(a,b) in scores:
                    hit=h>=c
                    k.extend(hit[a]&hit[b] if label=='pair' else hit if label=='all' else hit[m[label]])
                rows.append([seed,size,label,np.mean(k)])
    data=pd.DataFrame(rows,columns=['seed','size','group','value'])
    f=pd.read_csv('docs/f/paired.csv').query("mode=='equal'")
    for size,col in [(640,'recall_s'),(800,'recall_t')]:
        t=data[data['size']==size].merge(f,on=['seed','group'],validate='one_to_one')
        assert len(t)==15 and np.allclose(t.value,t[col])
    print(data.groupby(['size','group']).value.mean())


if __name__=='__main__':
    main()
