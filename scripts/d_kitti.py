"""Keep raw caches intact. Only remove boxes clipped to zero area for KITTI."""
from pathlib import Path
import sys
import json
import pickle
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.b2_kitti import evaluate


def valid_for_kitti(pred):
    clean={}
    scores=[]
    for fid,p in pred.items():
        box=p['car_boxes']
        score=p['car_conf']
        if not np.isfinite(box).all() or not np.isfinite(score).all() or (box[:,2:]<box[:,:2]).any():
            raise ValueError('Nonfinite or reversed prediction')
        keep=(box[:,2:]>box[:,:2]).all(1)
        scores.extend(score[~keep])
        clean[fid]={'car_conf':score[keep],'car_boxes':box[keep]}
    return clean,dict(zero_area=len(scores),maximum=float(max(scores,default=0.)))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    pred,counts=valid_for_kitti(pickle.loads((folder/'predictions_val.pkl').read_bytes()))
    result=evaluate(pred,ids=Path('configs/b2/val_ids.txt').read_text().split())
    (folder/'kitti.json').write_text(json.dumps(dict(result,**counts),indent=2))
    print(counts)
