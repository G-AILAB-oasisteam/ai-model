"""Post-run CPU teacher descriptors on Validation only. Never fit F3."""
import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.d_distill import region_maps
from scripts.d_eval import targets
from src.models.yolo11_baseline import YoloBaseline
from src.evaluation.matching import match_one_to_one

BASE=Path('outputs/d-backup/experiments/d')
REF=Path('outputs/b2-backup/experiments/b2')


def contrast(feature, area, ring):
    if not area.any() or not ring.any():
        return np.nan
    a=feature[:,area>0]@area[area>0]/area.sum()
    b=feature[:,ring].mean(1)
    return 1-float(a@b/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))


def mask_info():
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    sizes=meta.drop_duplicates('image_id').set_index('image_id')
    rows={}
    for fid,d,g,ig,sets,_ in targets():
        ids=np.flatnonzero(sets['small_L2'])
        if not len(ids):
            continue
        im=sizes.loc[fid]
        s=640/max(im.img_w,im.img_h)
        pad=np.array([round((640-round(k*s))/2-.1) for k in [im.img_w,im.img_h]]*2)
        b=(g*s+pad).clip(0,640)
        i=(ig*s+pad).clip(0,640)
        masks=region_maps(b,i)
        busy=np.zeros((80,80),bool)
        for l,t,r,bt in np.vstack((b,i)):
            busy[int(t//8):int(np.ceil(bt/8)),int(l//8):int(np.ceil(r/8))]=True
        regions=[]
        for j in ids:
            a=masks['selective'][j]
            inside=masks['foreground'][j].copy()
            inside[masks['edge'][j]>0]=0
            ring=binary_dilation(a>0,iterations=2)&~busy
            regions.append((j,a,inside,ring))
        rows[fid]=(d,g,ig,regions)
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    masks=mask_info()
    table=pd.read_csv(BASE/'report/metrics.csv').query("mode=='budget'").set_index(['family','seed'])
    records=[]
    for seed in (42,123,2026):
        for family,prefix in [('B2','b'),('F1','f1_'),('F2','f2_')]:
            name=prefix+str(seed)
            weights=(REF/name/'full' if prefix=='b' else BASE/name)/'weights/best.pt'
            net=YoloBaseline(str(weights),640,'cpu')
            pred=pickle.loads((BASE/name/'predictions_val.pkl').read_bytes())
            cut=table.at[(family,seed),'threshold']
            feats=[]
            hook=net.net.model[16].register_forward_hook(lambda m,x,y:feats.append(y[0].numpy().copy()))
            for fid,(drive,g,ig,regions) in masks.items():
                p=pred[fid]
                s=p['car_conf']
                m=match_one_to_one(p['car_boxes'],s,g,ig)
                hit=np.r_[s,-1.][m['gt_match_pred']]>=cut
                img,_,_=net.preprocess(f'data/data_object_image_2/training/image_2/{fid}.png')
                net.forward_raw(img)
                feature=feats.pop()
                for j,a,inside,ring in regions:
                    records.append(dict(seed=seed,family=family,fid=fid,j=j,drive=drive,valid=a.any(),
                        hit=int(hit[j]),iou=m['gt_match_iou'][j] if hit[j] else 0.,
                        edge=contrast(feature,a,ring),interior=contrast(feature,inside,ring)))
            hook.remove()
            print(name,flush=True)
    df=pd.DataFrame(records)
    assert len(df)==9*400
    key=['seed','fid','j']
    ref=df[df.family=='B2'].set_index(key).hit
    df=df.join(ref.rename('ref'),on=key,validate='many_to_one')
    df['only_model']=(df.hit>df.ref).astype(int)
    df['only_b2']=(df.hit<df.ref).astype(int)
    paired=df.interior.notna()&df.edge.notna()
    df['edge_subset']=df.edge.where(paired)
    df['inside_subset']=df.interior.where(paired)
    out=df.groupby(['family','seed','valid']).agg(gt=('hit','size'),drives=('drive','nunique'),
        hits=('hit','sum'),only_model=('only_model','sum'),only_b2=('only_b2','sum'),
        iou_zero_miss=('iou','mean'),edge_n=('edge','count'),edge=('edge','mean'),
        subset_n=('edge_subset','count'),edge_subset=('edge_subset','mean'),inside_subset=('inside_subset','mean'))
    out.to_csv('docs/d/teacher.csv')


if __name__=='__main__':
    main()
