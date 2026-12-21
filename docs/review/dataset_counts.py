"""CPU-only check of local KITTI annotations against the Experiment B run."""
from pathlib import Path
import csv, random, re, hashlib, zipfile
from collections import Counter

data=Path('data')
backup=next(Path('outputs').glob('backup-*'))
manifest={p:h for h,p in (x.split(maxsplit=1) for x in (backup/'inputs.sha256').read_text().splitlines())}
def checked(path):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest[str(path)],path
    return raw.decode()

raw=data/'training/label_2'
png=data/'data_object_image_2'
ids=sorted(p.stem for p in raw.glob('*.txt') if p.stem.isdigit())
assert ids==sorted(p.stem for p in (png/'training/image_2').glob('*.png') if p.stem.isdigit())
print('raw labeled',len(ids),'unlabeled',sum(p.stem.isdigit() for p in (png/'testing/image_2').glob('*.png')))
random.Random(42).shuffle(ids)
n,v=int(len(ids)*.70),int(len(ids)*.15)
with zipfile.ZipFile('outputs/review/devkit.zip') as z:
    rand=list(map(int,z.read('mapping/train_rand.txt').decode().strip().strip(',').split(',')))
    mapping=z.read('mapping/train_mapping.txt').decode().splitlines()
counts={}
for split,expected in zip(['train','val','test'],[ids[:n],ids[n:n+v],ids[n+v:]]):
    part=checked(data/f'splits/{split}_ids.txt').split()
    assert part==sorted(expected)==[Path(s).stem for s in (data/f'splits/{split}.txt').read_text().splitlines()]
    c=counts[split]=Counter()
    drives=set()
    for fid in part:
        c['images']+=1
        labels=checked(raw/(fid+'.txt')).splitlines()
        targets=(data/f'processed/labels/{fid}.txt').read_text().splitlines()
        assert all(t.split()[0]=='0' for t in targets)
        assert len(targets)==len(set(targets))
        c['YOLO']+=len(targets)
        cars=0
        for line in labels:
            t=line.split()
            if not t: continue
            c['rows']+=1
            c[t[0]]+=1
            if t[0]!='Car': continue
            cars+=1
            level=int(t[2])
            h=float(t[7])-float(t[5])
            c['L'+str(level)]+=1
            c[['<25','25-40','40-70','>=70'][sum(h>=s for s in (25,40,70))]]+=1
            if level==2 and h<40:
                c['smallL2']+=1
                drives.add(mapping[rand[int(fid)]-1].split()[1])
        assert cars==len(targets),fid
        c['noCar']+=cars==0
    print(split,'smallL2 drives',len(drives),'percentage',100*len(part)/len(ids))
counts['total']=sum(counts.values(),Counter())
for k in counts['total']:
    print(k,*[c[k] for c in counts.values()])
log=(backup/'logs/train.log').read_text(errors='replace')
epochs=re.findall(r'\b(\d+)/100\s+[^\n]*?328/328',log)
print('epochs completed',len(epochs),'unique',len(set(epochs)))
print([x[:130] for x in log.splitlines() if 'Closing dataloader' in x or 'epochs completed' in x or 'corrupt: 100%' in x][:5])
with open('experiments/yolo11n_finetune/full/results.csv') as f:
    assert [int(row['epoch']) for row in csv.DictReader(f)]==list(range(1,101))
assert set(map(int,epochs))==set(range(1,101))
print('samples',len(set(epochs))*n,'batches',len(set(epochs))*328)
