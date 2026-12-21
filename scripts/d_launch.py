"""Controlled D run on the existing prepaid Pod. No creation, deletion, or top-up."""
import sys, time, tarfile, fcntl, subprocess, shutil, re
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import b2_launch as b
from scripts.b2_launch import require, run, settings, describe, api, sha, timestamp, check

RUN='/workspace/ai-model-d'
DEST=Path('outputs/d-backup')
FILES='metrics.csv summary.csv paired.csv lodo.csv drives.csv froc.csv froc.png froc.pdf effects.png effects.pdf summary.md'.split()
MODELS=[p+str(s) for s in (42,123,2026) for p in ('b','f1_','f2_')]


def deadline(pod):
    rate=float(pod['cost'])
    require(0<rate<=5,'Invalid hourly price')
    end=timestamp(pod['startedAt']).timestamp()+min(21600,9.5*3600/rate)
    return int(min(end,timestamp(pod['stopAt']).timestamp()) if pod.get('stopAt') else end)


def reserve(pid,volume,start):
    pod=describe(pid)
    check(pod,pid,volume,start)
    limit=deadline(pod)
    if not pod.get('stopAt') or timestamp(pod['stopAt']).timestamp()>limit:
        api('pods/'+pid,'PATCH',{'stopAt':datetime.fromtimestamp(limit,timezone.utc).isoformat().replace('+00:00','Z')})
    verified=describe(pid)
    check(verified,pid,volume,start)
    require(verified['stopAt'] and timestamp(verified['stopAt']).timestamp()<=limit and limit>time.time()+900,'Stop reservation failed')
    print('Server stop',verified['stopAt'],flush=True)
    return verified,deadline(verified)-600


def start_existing(pid,volume,start):
    pod=describe(pid)
    require(pod['id']==pid and pod['gpu']['id']=='NVIDIA GeForce RTX 4090' and pod['gpu']['count']==1
        and pod['mounts']['network']==[dict(path='/workspace',volumeId=volume)] and not pod['locked'],'Unexpected resources')
    if start:
        balance=api('billing/balance')
        rate=float(pod['cost'])
        require(balance['billingMode']=='PREPAID' and 0<rate*6<=9.5 and float(balance['balanceAmount'])>=rate*6,
                'Budget or balance insufficient')
        require(pod['status']=='EXITED' and 'start' in pod['actions'] and not Path('outputs/d-start').exists(),'Not a fresh start')
        Path('outputs/d-start').write_text(str(time.time()))
        api('pods/'+pid+'/action','POST',{'action':'start'})
    for _ in range(60):
        try:
            pod=describe(pid)
            if pod['status']=='RUNNING':
                break
        except RuntimeError:
            pass
        time.sleep(4)
    require(pod['status']=='RUNNING','Check start status')
    try:
        return reserve(pid,volume,pod['startedAt'])
    except Exception:
        b.stop(pod,volume)
        raise


def remote(pod,command,**kwargs):
    from scripts.d_proxy import remote as proxy_remote
    return proxy_remote(pod,command,**kwargs)


def deploy(pod, revision, limit):
    require(re.fullmatch('[0-9a-f]{40}', revision), 'Expected full git commit')
    source = subprocess.check_output(['git','archive',revision,'scripts','configs','src','tests'])
    remote(pod, f"""mkdir -p {RUN}; cd {RUN}
    test "$(pwd -P)" = {RUN}
    if [ -f revision ]; then test "$(cat revision)" = {revision}; cat >/dev/null
    else
      tar --no-same-owner -xf -
      echo {revision} >revision
    fi
    mkdir -p outputs/review state logs
    """, input=source)
    remote(pod, f"""cd {RUN}
    cat >outputs/review/devkit.zip.upload
    mv outputs/review/devkit.zip.upload outputs/review/devkit.zip
    """, input=b.DEVKIT.read_bytes())
    remote(pod, f"""cd {RUN}
    test "$RUNPOD_POD_ID" = {pod["id"]}
    mkdir -p data
    for path in .venv yolo11n.pt data/data_object_image_2 data/training data/metadata data/processed; do
      test -e {b.ORIGINAL}/$path
      test -L $path || ln -s {b.ORIGINAL}/$path $path
      test "$(readlink "$path")" = {b.ORIGINAL}/$path
    done
    if ! test -s state/complete; then
      PYTHONDONTWRITEBYTECODE=1 D_DEADLINE={int(limit)} nohup bash scripts/d_run.sh >>logs/driver.log 2>&1 </dev/null &
    fi
    """)


def verify(dest,revision):
    required={Path('report')/n for n in FILES}
    required.update(Path('config')/n for n in ['revision','manifest.csv','train.yaml','packages.txt','train_data.yaml'])
    for name in MODELS:
        files=['predictions_val.pkl','experiment_config.yaml','speed.json','kitti.json']
        if name.startswith('f'):
            files+=['weights/best.pt','weights/last.pt','results.csv','args.yaml']
        required.update(Path(name)/n for n in files)
    seen=set()
    for line in (dest/'results.sha256').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        p=Path(name)
        require('..' not in p.parts and p.parts[:2]==('experiments','d') and p not in seen,'Invalid manifest')
        require(sha(dest/p)==digest,'Digest mismatch '+name)
        seen.add(p)
    for item in required:
        p=Path('experiments/d')/item
        require(p in seen and (dest/p).stat().st_size>0,'Missing '+str(item))
    folder=dest/'experiments/d/config'
    for file in ('manifest.csv','train.yaml'):
        require(sha(folder/file)==sha(Path('configs/b2')/file),'Protocol mismatch')
    require((folder/'revision').read_text().strip()==revision and (dest/'state/complete').read_text().strip(),'Incomplete')
    print('Verified',len(seen),'hashes',flush=True)


def backup(pod,revision):
    DEST.mkdir(parents=True,exist_ok=True)
    archive=DEST/'results.tar'
    with archive.open('wb') as f:
        remote(pod,f'cd {RUN}; sha256sum --quiet -c results.sha256; tar -cf - experiments/d state logs results.sha256',stdout=f)
    with tarfile.open(archive) as tar:
        for m in tar:
            require(m.isfile() or m.isdir(),'Invalid member')
            tar.extract(m,DEST,filter='data')
    verify(DEST,revision)


def publish():
    folder=Path('docs/d/results')
    folder.mkdir(parents=True,exist_ok=True)
    files=[]
    for name in FILES:
        src=DEST/'experiments/d/report'/name
        dst=folder/name
        require(src.stat().st_size<2000000 and (not dst.exists() or sha(src)==sha(dst)),'Unsafe report')
        shutil.copyfile(src,dst)
        files.append(str(dst))
    require(run('git','branch','--show-current')=='experiment' and run('git','remote','get-url','--push','origin')=='https://github.com/'+b.REPO+'.git','Wrong remote')
    run('git','add','--',*files)
    run(sys.executable,'scripts/c_scan.py')
    if run('git','diff','--cached','--name-only','--',*files):
        run('git','commit','--only','-m','[exp] #36 Validation F1 F2 B2 세 시드 대응 결과','--',*files)
    run('git','push','origin','HEAD:refs/heads/experiment')
    require(run('git','rev-parse','HEAD')==run('git','ls-remote','origin','refs/heads/experiment').split()[0],'Push failed')


def execute(start=False):
    pid,volume=settings()
    with open('outputs/d.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        marker=Path('outputs/d-source')
        if not marker.exists():
            marker.write_text(run('git','rev-parse','HEAD'))
        revision=marker.read_text().strip()
        pod,limit=start_existing(pid,volume,start)
        for attempt in range(3):
            try:
                deploy(pod,revision,limit)
                break
            except subprocess.CalledProcessError:
                if attempt==2:
                    raise
                time.sleep(10)
        b.remote=remote
        b.RUN=RUN
        b.monitor(pod,limit)
        for attempt in range(3):
            try:
                backup(pod,revision)
                break
            except (subprocess.CalledProcessError,tarfile.TarError):
                if attempt==2:
                    raise
                time.sleep(8)
        try:
            publish()
        finally:
            b.stop(pod,volume)


if __name__=='__main__':
    require(sys.argv[1:] in (['--start'],['--resume']),'Explicit start or resume required')
    execute(sys.argv[1]=='--start')
