"""CPU feasibility only. Accumulate unambiguous P3 perimeter weights from Train."""
from pathlib import Path
import numpy as np
import pandas as pd


def area(rects, x, y, step):
    a,b,c,d=rects.T[:,:,None]
    return (np.minimum(c,x+step)-np.maximum(a,x)).clip(0)*(np.minimum(d,y+step)-np.maximum(b,y)).clip(0)


def mass(box, blockers, step=8, width=4):
    # Integrate over P3 directly, equivalent to summing four P2 cell areas.
    a,b,c,d=box
    x0,y0=np.floor(np.array([a,b])/step).astype(int)
    x1,y1=np.ceil(np.array([c,d])/step).astype(int)
    x,y=np.meshgrid(np.arange(x0,x1)*step,np.arange(y0,y1)*step)
    x,y=x.ravel(),y.ravel()
    inner=np.array([a+width,b+width,c-width,d-width])
    left,top,right,bottom=blockers.T
    blockers=blockers[(left<c)&(top<d)&(right>a)&(bottom>b)]
    ring=area(np.array([box]),x,y,step)[0]-area(inner[None],x,y,step)[0]
    keep=ring.copy()
    if len(blockers):
        # Partition on all rectangle edges. Each tile is either fully blocked or fully free.
        xs=np.unique(np.r_[x,x+step,a,c,inner[::2],blockers[:,::2].ravel()])
        ys=np.unique(np.r_[y,y+step,b,d,inner[1::2],blockers[:,1::2].ravel()])
        xs,ys=xs[(xs>=a)&(xs<=c)],ys[(ys>=b)&(ys<=d)]
        u,v=np.meshgrid((xs[1:]+xs[:-1])/2,(ys[1:]+ys[:-1])/2)
        free=(u<a+width)|(u>c-width)|(v<b+width)|(v>d-width)
        for l,t,r,bt in blockers:
            free &= ~((u>l)&(u<r)&(v>t)&(v<bt))
        idx=(v//step-y0)*(x1-x0)+(u//step-x0)
        keep=np.bincount(idx.astype(int).ravel(),weights=(free*np.outer(np.diff(ys),np.diff(xs))).ravel(),minlength=len(x))
    return dict(zip(zip(x//step,y//step),keep)),ring.sum()


def assign(boxes,ignore):
    winners={}
    total=[]
    for j,box in enumerate(boxes):
        cells,before=mass(box,np.vstack([np.delete(boxes,j,axis=0),ignore]))
        total.append(before)
        for k,w in cells.items():
            if w<=0:
                continue
            prior=winners.get(k,(-1,0))[1]
            if abs(w-prior)<1e-9:
                winners[k]=(-1,w)
            elif w>prior:
                winners[k]=(j,w)
    out=[{} for _ in boxes]
    for k,(j,w) in winners.items():
        if j>=0:
            out[j][k]=w
    result=[]
    for cells,den in zip(out,total):
        s=sum(cells.values())
        result.append(({k:w/s for k,w in cells.items()},s/den if den else 0))
    return result


def main():
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    ids=Path('configs/b2/train_ids.txt').read_text().split()
    rows=[]
    for _,f in meta[meta.image_id.isin(ids)].groupby('image_id'):
        g=f[f.type=='Car']
        if not len(g):
            continue
        im=g.iloc[0]
        r=640/max(im.img_w,im.img_h)
        pad=np.array([round((640-round(r*x))/2-.1) for x in (im.img_w,im.img_h)]*2)
        cols=['x1','y1','x2','y2']
        result=assign(g[cols].values*r+pad,f[f.type.isin(['Van','DontCare'])][cols].values*r+pad)
        for obj,(weights,frac) in zip(g.itertuples(),result):
            rows.append(dict(small=obj.bbox_h<40,occ=obj.occlusion,cells=len(weights),
                             empty=int(not weights),fraction=frac))
    assert len(rows)==20041
    df=pd.DataFrame(rows)
    df.groupby(['small','occ']).agg(gt=('cells','size'),empty=('empty','sum'),median_cells=('cells','median'),
        retained_area_mean=('fraction','mean')).to_csv('docs/c/boundary.csv')


if __name__=='__main__':
    main()
