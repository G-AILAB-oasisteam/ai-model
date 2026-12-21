"""Independent checks against raw images, annotations and the KITTI devkit."""
import argparse
import hashlib
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KIT = Path('outputs/review/devkit.zip')
CONFIG = Path('configs/b2')
CACHE = Path('outputs/b2')
RAW = Path('data/data_object_image_2/training/image_2')
LABELS = Path('data/training/label_2')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_frame(path):
    fid = path.stem
    buf = path.read_bytes()
    with Image.open(io.BytesIO(buf)) as im:
        w, h = im.size
        thumb = np.asarray(im.convert('L').resize((96, 32), Image.Resampling.BILINEAR), dtype=np.float32).ravel()
    label = (LABELS / (fid+'.txt')).read_bytes()
    expected = []
    for line in label.decode().splitlines():
        items = line.split()
        if items[0] != 'Car':
            continue
        x, y, r, b = [max(0., min(float(v), cap)) for v, cap in zip(items[4:8], (w,h,w,h))]
        check(r>x and b>y, fid+' invalid box')
        expected.append(f'0 {(x+r)/(2*w):.6f} {(y+b)/(2*h):.6f} {(r-x)/w:.6f} {(b-y)/h:.6f}')
    actual = Path(f'data/processed/labels/{fid}.txt').read_text().splitlines()
    check(expected == actual and len(set(actual)) == len(actual), fid+' label mismatch')
    link=Path(f'data/processed/images/{fid}.png')
    check(link.samefile(path),fid+' link')
    return (fid,hashlib.sha256(buf).hexdigest(),hashlib.sha256(label).hexdigest(),len(actual)),thumb


def scan():
    CACHE.mkdir(exist_ok=True,parents=True)
    paths=sorted(RAW.glob('[0-9]'*6+'.png'))
    check(len(paths)==7481 and {p.stem for p in paths}=={p.stem for p in LABELS.glob('[0-9]'*6+'.txt')},'file ids')
    with ThreadPoolExecutor(max_workers=6) as pool:
        records, thumbs=zip(*pool.map(read_frame,paths))
    frame=pd.DataFrame(records,columns=['image_id','sha256','label_sha256','cars'])
    check(frame.sha256.nunique()==7481 and frame.cars.sum()==28742,'duplicate image or missing GT')
    frame.to_csv(CACHE/'scan.csv',index=False)
    np.save(CACHE/'thumb.npy',np.stack(thumbs))
    print('verified raw files',len(frame),frame.cars.sum())


def verify():
    for entry in (CONFIG/'SHA256SUMS').read_text().splitlines():
        digest, name=entry.split(maxsplit=1)
        check(hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, name)
    frame=pd.read_csv(CONFIG/'manifest.csv',dtype={'image_id':str})
    check(frame.image_id.tolist()==[f'{i:06}' for i in range(7481)],'image coverage')
    checks=pd.read_csv(CACHE/'scan.csv',dtype={'image_id':str})
    pd.testing.assert_frame_equal(frame[checks.columns],checks)
    check(len(set(frame.drive))==141 and not frame.duplicated(['drive','frame']).any(),'drive mapping')
    check(frame.sha256.is_unique and frame.cars.sum()==28742,'unique image content')
    check(hashlib.sha256(KIT.read_bytes()).hexdigest()=='ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1','kit')
    with zipfile.ZipFile(KIT) as archive:
        rand=np.fromstring(archive.read('mapping/train_rand.txt').decode().strip().rstrip(','),dtype=int,sep=',')
        lines=archive.read('mapping/train_mapping.txt').decode().splitlines()
    check(sorted(rand)==list(range(1,7482)) and len(lines)==7481,'permutation')
    check(rand[0]==7282 and lines[7281].split()[1:]==['2011_09_28_drive_0106_sync','0000000048'],'example')
    for i,r in enumerate(frame.itertuples()):
        date,drive,f=lines[rand[i]-1].split()
        check(re.fullmatch(r'2011_\d\d_\d\d_drive_\d{4}_sync',drive) and drive.startswith(date)
              and r.drive==drive and r.frame==int(f) and r.frame>=0, 'mapping '+r.image_id)
    for s,n in [('train',99),('val',21),('test',21)]:
        x=frame[frame.split==s]
        check(x.drive.nunique()==n and x.image_id.tolist()==(CONFIG/(s+'_ids.txt')).read_text().split(),s)
        y=frame[frame.split!=s]
        for col in ['image_id','drive','sha256']:
            check(not set(x[col]).intersection(y[col]),s+' overlap '+col)
    check(set(frame.split)=={'train','val','test'},'unknown split')
    print('Verified 7481 images, 28742 cars, 141 drives. No cross-split ID, drive or SHA256 overlap.')
    return frame


def similarity(frame):
    x=np.load(CACHE/'thumb.npy')
    x-=x.mean(axis=1,keepdims=True)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    check((norm>0).all(),'constant image')
    x/=norm
    rows=[]
    for a,b in [('train','val'),('train','test'),('val','test')]:
        ia=frame.index[frame.split==a].to_numpy()
        ib=frame.index[frame.split==b].to_numpy()
        scores=x[ib]@x[ia].T
        if (a,b)==('train','test'):
            flagged=frame.image_id.iloc[ib[scores.max(1)>=.9]]
            dest=CONFIG/'near_test.txt'
            content=''.join(fid+'\n' for fid in flagged)
            if dest.exists():
                check(dest.read_text()==content, 'visual flag list changed')
            else:
                dest.write_text(content)
        r,c=np.unravel_index(scores.argmax(),scores.shape)
        both=(frame.cars.iloc[ib].to_numpy()[:,None]>0)&(frame.cars.iloc[ia].to_numpy()[None,:]>0)
        rows.append(dict(car_pairs_ge90=int(((scores>=.9)&both).sum()),
                         car_query_ge90=int(((scores>=.9)&both).any(axis=1).sum()),
                         car_max=float(scores[both].max()),reference=a,query=b,pairs=scores.size,query_images=len(ib),
                         median_nearest=float(np.median(scores.max(1))),maximum=float(scores[r,c]),
                         pairs_ge90=int((scores>=.9).sum()),pairs_ge95=int((scores>=.95).sum()),
                         query_ge90=int((scores.max(1)>=.9).sum()),
                         ref_id=frame.image_id.iloc[ia[c]],query_id=frame.image_id.iloc[ib[r]]))
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv('docs/b2/visual.csv',index=False)
    df.to_json('docs/b2/visual.json',orient='records',indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scan',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--visual',action='store_true')
    args=parser.parse_args()
    if args.scan:
        scan()
    if args.verify or args.visual:
        frozen=verify()
        if args.visual:
            similarity(frozen)
