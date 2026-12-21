"""2x2 Train-only area-mask support diagnostic for F3."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.c_boundary import mass


def compare(boxes, ignore, edge, exclude):
    # Hold unique P3 ownership constant across all four designs.
    scores = {}
    areas = []
    for i, b in enumerate(boxes):
        blocks = np.vstack((np.delete(boxes,i,axis=0),ignore)) if exclude else np.empty((0,4))
        cells, area = mass(b, blocks, width=4 if edge else 640)
        areas.append(area)
        for key,w in cells.items():
            if w > 0:
                scores.setdefault(key,[]).append((w,i))
    count = np.zeros(len(boxes),int)
    weight = np.zeros(len(boxes))
    for values in scores.values():
        values.sort(reverse=True)
        w,i = values[0]
        if len(values)>1 and w-values[1][0]<1e-9:
            continue
        count[i]+=1
        weight[i]+=w
    return count,weight/areas,weight/np.prod(boxes[:,2:]-boxes[:,:2],axis=1)


def main():
    ids = pd.read_csv('configs/b2/manifest.csv',dtype={'image_id':str}).query("split=='train'")
    assert set(ids.image_id)==set(Path('configs/b2/train_ids.txt').read_text().split())
    drives=ids.set_index('image_id').drive
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    cols=['x1','y1','x2','y2']
    rows=[]
    for fid,f in meta[meta.image_id.isin(drives.index)].groupby('image_id'):
        g=f[f.type=='Car']
        target=np.flatnonzero((g.bbox_h<40)&(g.occlusion==2))
        if not len(target):
            continue
        im=g.iloc[0]
        r=640/max(im.img_w,im.img_h)
        pad=np.array([round((640-round(r*x))/2-.1) for x in (im.img_w,im.img_h)]*2)
        boxes=g[cols].values*r+pad
        ignore=f[f.type.isin(['Van','DontCare'])][cols].values*r+pad
        for edge in (False,True):
            for exclude in (False,True):
                count,frac,full=compare(boxes,ignore,edge,exclude)
                for j in target:
                    b=boxes[j]
                    rows.append((edge,exclude,drives[fid],count[j],frac[j],full[j],min(b[2:]-b[:2])<=8))
    frame=pd.DataFrame(rows,columns=['edge','exclude','drive','cells','frac','full','thin'])
    results=[]
    for (edge,exclude),g in frame.groupby(['edge','exclude']):
        assert len(g)==1726
        keep=g.cells>0
        support=g[keep].drive.value_counts(normalize=True)
        loo=(keep.sum()-keep.groupby(g.drive).sum())/(len(g)-g.drive.value_counts())
        results.append(dict(edge=edge,exclude=exclude,gt=len(g),thin=g.thin.sum(),empty=(~keep).sum(),
            median_cells=g.cells.median(),retained_mean=g.frac.mean(),full_mean=g.full.mean(),
            drives=g.drive.nunique(),active_drives=len(support),top_share=support.max(),
            effective_drives=1/(support**2).sum(),coverage=keep.mean(),loo_min=loo.min(),loo_max=loo.max()))
    pd.DataFrame(results).to_csv('docs/c/masks.csv',index=False)


if __name__=='__main__':
    main()
