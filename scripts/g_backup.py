"""Verify explicit required G artifacts independently of remote manifest and local tar."""
from pathlib import Path
import subprocess,tarfile,time,re,json
from scripts import b2_launch as b
from scripts.g_launch import RUN,LOCAL
from scripts.d_proxy import remote

DEST=Path('outputs/g-backup')
BASE=Path('experiments/g')
SEEDS=(42,123,2026)


def names(root):
    models=['base'+str(s) for s in SEEDS]+[f'b{s}_{z}' for s in SEEDS for z in (640,800)]
    models.extend(['control42','pair42'])
    for kind in ('pair','direct'):
        if kind=='direct':
            models.append('direct42')
        val=(root/(kind+'.decision')).read_text().strip()
        b.require(val in ('yes','no'),'Unknown gate')
        if val=='yes':
            for seed in SEEDS:
                model=f'{kind}full{seed}'
                if (root/'budget.stop').exists() and not (root/model).exists():
                    break
                models.append(model)
            break
    return models


def required(root):
    files={'config/'+s for s in ['manifest.csv','train.yaml','train_data.yaml','packages.txt','events','extension','revision']}
    files.update(f'speed_{s}_{z}.json' for s in SEEDS for z in (640,800,960))
    for m in names(root):
        files.update(m+'/'+n for n in ('predictions_val.pkl','experiment_config.yaml','kitti.json',
                                       'metrics.csv','drives.csv','froc.csv'))
        if not re.fullmatch('b[0-9]+_[0-9]+',m):
            files.update(m+'/'+n for n in ('args.yaml','results.csv','weights/best.pt','weights/last.pt'))
    files.add('pair.decision')
    if (root/'pair.decision').read_text().strip()=='no':
        files.add('direct.decision')
    return {BASE/name for name in files}


def verify(dest):
    seen=set()
    for line in (dest/'transfer.sha256').read_text().splitlines():
        digest,item=line.split(maxsplit=1)
        path=Path(item)
        b.require('..' not in path.parts and path.parts[0] in ('experiments','logs','state','results.sha256')
                  and path not in seen,'Malformed transfer manifest')
        b.require(b.sha(dest/path)==digest,'Backup digest mismatch '+item)
        seen.add(path)
    needed=required(dest/BASE)
    b.require(needed<=seen and all((dest/n).stat().st_size for n in needed),'Required backup missing')
    b.require((dest/BASE/'config/revision').read_bytes()==(LOCAL/'revision').read_bytes() or
              (dest/BASE/'config/revision').read_text().strip()==(LOCAL/'revision').read_text().strip(),'Revision mismatch')
    official={Path(line.split(maxsplit=1)[1]):line.split()[0] for line in (dest/'results.sha256').read_text().splitlines()}
    b.require(all(official.get(p)==b.sha(dest/p) for p in needed),'Remote manifest missing required file')
    print('Verified files',len(seen),'required',len(needed),flush=True)
    return dict(verified=len(seen),required=len(needed),remote=len(official),manifest_sha256=b.sha(dest/'results.sha256'))


def backup(pod):
    DEST.mkdir(exist_ok=True,parents=True)
    archive=DEST/'results.tar.gz'
    with archive.open('wb') as f:
        remote(pod,f"""cd {RUN}
        test -s state/complete
        sha256sum --quiet -c results.sha256
        find experiments/g logs state results.sha256 -type f ! -name 'epoch*.pt' ! -name '*.jpg' ! -name '*.png' -print0 | sort -z | xargs -0 sha256sum >transfer.sha256
        tar --exclude='epoch*.pt' --exclude='*.jpg' --exclude='*.png' -czf - experiments/g logs state results.sha256 transfer.sha256
        """,stdout=f)
    with tarfile.open(archive) as t:
        for m in t:
            b.require(m.isfile() or m.isdir(),'Unexpected file type')
            t.extract(m,DEST,filter='data')
    result=verify(DEST)
    (LOCAL/'verified.json').write_text(json.dumps(result))


def publish():
    subprocess.run(['.venv/bin/python','-m','scripts.g_report'],check=True)
    files=['docs/g/results/'+n for n in ('metrics.csv','speed.csv','training.csv','paired.csv','summary.csv','backup.json','pair.png')]
    b.require(b.run('git','branch','--show-current')=='experiment' and
              b.run('git','remote','get-url','--push','origin')=='https://github.com/'+b.REPO+'.git','Unexpected repository')
    b.run('git','add','--',*files)
    b.run('.venv/bin/python','scripts/c_scan.py')
    b.run('git','diff','--cached','--check')
    if b.run('git','diff','--cached','--name-only','--',*files):
        b.run('git','commit','--only','-m','[exp] #41 G 학습 및 검증 집계','--',*files)
    b.run('git','push','origin','experiment')
    b.require(b.run('git','rev-parse','HEAD')==b.run('git','ls-remote','origin','refs/heads/experiment').split()[0],'Push mismatch')


def finish(pod):
    for i in range(3):
        try:
            backup(pod)
            break
        except Exception as e:
            print('Backup failure',type(e).__name__,flush=True)
            if i==2:
                raise
            time.sleep(10)
    try:
        publish()
    finally:
        b.stop(pod,b.settings()[1])
        print('Final status',b.describe(pod['id'])['status'],flush=True)
