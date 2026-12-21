"""Run after audit.py. Compare same-drive temporal neighbors with random other drives."""
from audit import df,inputs,digest,Path,np
from PIL import Image
from functools import lru_cache
@lru_cache(None)
def thumb(i):
    p=Path(f'data/data_object_image_2/training/image_2/{i:06}.png')
    assert digest(p)==inputs[str(p)]
    with Image.open(p) as im:
        a=np.asarray(im.convert('L').resize((96,32),Image.Resampling.BILINEAR),dtype=float).ravel()
    a-=a.mean()
    return a/np.linalg.norm(a)
rng=np.random.default_rng(42)
train=df[df.split=='train']
pairs=[]
for r in df[df.split=='test'].itertuples():
    x=train[(train.drive==r.drive)&((train.frame-r.frame).abs()==1)]
    if len(x):
        idx=x.image_id.min()
        ctrl=rng.choice(train.image_id[train.drive!=r.drive])
        t=thumb(r.image_id)
        pairs.append((t@thumb(idx),t@thumb(ctrl)))
a,b=np.array(pairs).T
print('thumbnail correlation',len(a),np.median(a),np.median(b),(a>b).sum(),(a>=.9).sum(),(b>=.9).sum())
