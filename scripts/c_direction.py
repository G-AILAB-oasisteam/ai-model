"""Validation-only direct CPU replay with raw DFL, no GPU and no Test."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import torch
import pandas as pd
import numpy as np
from torchvision.ops import nms, box_convert
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from scripts.c_features import dispersion
from scripts.c_quality import BASE, OUT, evaluate, iou_matrix, match_one_to_one


def direction(box, v):
    if not len(box):
        return np.zeros((0,2))
    iou = iou_matrix(box,box)
    np.fill_diagonal(iou,0)
    idx = iou.argmax(1)
    overlap = iou.max(1)
    center = (box[:,:2]+box[:,2:])/2
    delta = (center[idx]-center)/np.maximum(box[:,2:]-box[:,:2],1.)
    i = np.arange(len(box))
    ax = np.abs(delta).argmax(1)
    return np.column_stack([overlap,overlap*np.sign(delta[i,ax])*(v[i,ax+2]-v[i,ax])])


@torch.inference_mode()
def extract(net,fid,gt,ig,drive,occ,h):
    im=cv2.imread(f'data/data_object_image_2/training/image_2/{fid}.png')
    scale=640/max(im.shape[:2])
    pad=np.array([round((640-round(k*scale))/2-.1) for k in im.shape[:2][::-1]]*2)
    im=LetterBox((640,640),auto=False)(image=im)
    pred,raw=net(torch.tensor(im[:,:,::-1].copy()).permute(2,0,1)[None].float()/255)
    idx=torch.where(pred[0,4]>.01)[0]
    score=pred[0,4,idx]
    b=box_convert(pred[0,:4,idx].T,'cxcywh','xyxy')
    wh=(b[:,2:]-b[:,:2]).clamp_min(1)
    d=dispersion(raw['boxes'][0,:,idx].T.reshape(-1,4,16))
    stride=net.stride.repeat_interleave(torch.tensor([6400,1600,400]))[idx,None]
    v=d[:,:,2]/(wh.repeat(1,2)/stride).clamp_min(1).square()
    overlap,side=direction(b.numpy(),v.numpy()).T
    feats=np.column_stack([torch.logit(score,eps=1e-7),torch.log(wh),overlap,d.mean(1)[:,0],
                           v.mean(1),side])
    keep=nms(b,score,.7)[:300].numpy()
    box=b.numpy()[keep]
    y=match_one_to_one(box,score.numpy()[keep],gt*scale+pad,ig*scale+pad)['pred_label']
    return drive,box,gt*scale+pad,ig*scale+pad,feats[keep],y,None,occ,h


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    ids=pd.read_csv('configs/b2/manifest.csv',dtype={'image_id':str}).query("split=='val'")
    meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    grouped=dict(tuple(meta[meta.image_id.isin(ids.image_id)].groupby('image_id')))
    folds=np.zeros(len(ids),int)
    for k,(_,test) in enumerate(GroupKFold(3).split(ids,groups=ids.drive)):
        folds[test]=k
    rows=[]
    for seed in [42,123,2026]:
        net=YOLO(BASE/f'b{seed}/full/weights/best.pt').model.cpu().float().eval()
        frames=[]
        for r in ids.itertuples():
            g=grouped[r.image_id]
            car=g[g.type=='Car']
            cols=['x1','y1','x2','y2']
            frames.append(extract(net,r.image_id,car[cols].values,g[g.type.isin(['Van','DontCare'])][cols].values,
                                  r.drive,car.occlusion.values,car.bbox_h.values))
        x,y=[np.concatenate([f[j] for f in frames]) for j in (4,5)]
        lengths=[len(f[1]) for f in frames]
        ff=np.repeat(folds,lengths)
        for name,cols in [('raw',[]),('context',[0,1,2,3]),('entropy',[0,1,2,3,4]),
                          ('excess',[0,1,2,3,5]),('direction',[0,1,2,3,5,6])]:
            score=1/(1+np.exp(-x[:,0]))
            if cols:
                for k in range(3):
                    tr=(ff!=k)&(y!='ignore')
                    z=StandardScaler().fit(x[tr][:,cols]).transform(x[:,cols])
                    lr=LogisticRegression(max_iter=500).fit(z[tr],y[tr]=='tp')
                    score[ff==k]=lr.predict_proba(z[ff==k])[:,1]
            rows.extend(evaluate(frames,np.split(score,np.cumsum(lengths)[:-1]),folds,seed,name)[0])
            print(seed,name,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'direction.csv',index=False)


if __name__=='__main__':
    main()
