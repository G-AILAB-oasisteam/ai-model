"""G-only controller. Starts one pinned Pod once. Never deletes resources."""
import sys,time,re,subprocess,fcntl,tarfile
from datetime import datetime,timezone
from pathlib import Path
from scripts import b2_launch as b
from scripts.b2_launch import settings,api,describe,check,require,timestamp,run
from scripts.d_proxy import remote

RUN='/workspace/ai-model-g'
LOCAL=Path('outputs/g')
START=LOCAL/'start'


def deadline(rate,start):
    require(0<rate<=1.50,'Unexpected hourly rate')
    return int(start+min(27600,12*3600/rate))


def request_start(pid):
    import json
    key=(Path.home()/'.config/runpod/api_key').read_text().strip()
    require(key and not any(c in key for c in ('"',chr(92),chr(10),chr(13))),'Invalid key format')
    r=subprocess.run(['curl','-q','-sS','--max-time','20','-K','-','-H','Content-Type: application/json',
        '--data',json.dumps(dict(action='start')),'-w',chr(10)+'%{http_code}',
        'https://api.runpod.io/v2/pods/'+pid+'/action'],
        input='header = "Authorization: Bearer '+key+'"'+chr(10),text=True,capture_output=True)
    body,_,code=r.stdout.rpartition(chr(10))
    if not code.startswith('2'):
        try:
            msg=str(json.loads(body).get('detail','')).replace(key,'[redacted]')
        except ValueError:
            msg='unknown'
        print('start HTTP',code,'curl',r.returncode,re.sub(r'[a-zA-Z0-9_-]{16,}','[id]',msg)[:220],flush=True)
        require(describe(pid)['status']!='EXITED','Start declined')


def boot(start):
    pid,v=settings()
    p=describe(pid)
    require(p['id']==pid and p['gpu']['id']=='NVIDIA GeForce RTX 4090' and p['gpu']['count']==1
        and p['mounts']['network']==[dict(path='/workspace',volumeId=v)] and not p['locked'],'Wrong resource')
    if start:
        z=api('billing/balance')
        require(z['billingMode']=='PREPAID' and float(z['balanceAmount'])>=15,'Insufficient funds')
        require(p['status']=='EXITED' and 'start' in p['actions'],'Expected EXITED')
        deadline(float(p['cost']),time.time())
        if START.exists():
            require(not p.get('stopAt') and timestamp(p['startedAt']).timestamp()<float(START.read_text()),'Previously started')
            START.rename(LOCAL/('declined-'+str(int(time.time()))))
        with START.open('x') as f:
            f.write(str(time.time()))
        request_start(pid)
    for _ in range(60):
        try:
            p=describe(pid)
            if p['status']=='RUNNING':
                break
        except RuntimeError:
            pass
        time.sleep(3)
    require(p['status']=='RUNNING','Start unconfirmed')
    t=timestamp(p['startedAt']).timestamp()
    marker=float(START.read_text())
    require(abs(t-marker)<600,'Unexpected start time')
    try:
        check(p,pid,v,p['startedAt'])
        end=deadline(float(p['cost']),min(t,marker))
        if not p.get('stopAt') or timestamp(p['stopAt']).timestamp()>end:
            api('pods/'+pid,'PATCH',{'stopAt':datetime.fromtimestamp(end,timezone.utc).isoformat().replace('+00:00','Z')})
        q=describe(pid)
        check(q,pid,v,p['startedAt'])
        stop=timestamp(q['stopAt']).timestamp()
        require(time.time()+1900<stop<=end,'Server stop unverified')
        print('RUNNING',q['startedAt'],q['cost'],'stopAt',q['stopAt'],flush=True)
        return q,int(stop)-1800
    except Exception:
        b.stop(p,v)
        raise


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
    grep -qs " /workspace " /proc/mounts; test "$(df -Pk /workspace | tail -1 | awk '{{print $4}}')" -gt 6000000; mkdir -p data outputs/b2-backup/experiments; test -L outputs/b2-backup/experiments/b2 || ln -s /workspace/ai-model-b2/experiments/b2 outputs/b2-backup/experiments/b2
    for path in .venv yolo11n.pt data/data_object_image_2 data/training data/metadata data/processed; do
      test -e {b.ORIGINAL}/$path
      test -L $path || ln -s {b.ORIGINAL}/$path $path
      test "$(readlink "$path")" = {b.ORIGINAL}/$path
    done
    if ! test -s state/complete; then
      PYTHONDONTWRITEBYTECODE=1 G_DEADLINE={int(limit)} nohup bash scripts/g_run.sh >>logs/driver.log 2>&1 </dev/null &
    fi
    """)


def execute(action):
    LOCAL.mkdir(exist_ok=True,parents=True)
    with (LOCAL/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        src=LOCAL/'revision'
        if action=='--start' and not src.exists():
            with src.open('x') as f:
                f.write(run('git','rev-parse','HEAD'))
        revision=src.read_text().strip()
        p,limit=boot(action=='--start')
        for i in range(8):
            try:
                deploy(p,revision,limit)
                break
            except (subprocess.CalledProcessError,KeyError,TypeError,ValueError):
                if i==7:
                    b.stop(p,settings()[1])
                    raise
                time.sleep(8)
        b.RUN,b.remote=RUN,remote
        b.monitor(p,limit)
        from scripts.g_backup import finish
        finish(p)


if __name__=='__main__':
    require(sys.argv[1:] in (['--start'],['--resume']),'Choose --start or --resume')
    execute(sys.argv[1])
