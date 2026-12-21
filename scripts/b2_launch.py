"""Local B2 orchestrator. Default mode performs offline checks only."""
import argparse
import fcntl
import hashlib
import ipaddress
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time
from datetime import datetime, timezone

if __package__:
    from .pod_guard import api, timestamp
else:
    from pod_guard import api, timestamp

ROOT = Path(__file__).resolve().parents[1]
RUN = '/workspace/ai-model-b2'
ORIGINAL = '/workspace/ai-model'
REPO = 'G-AILAB-oasisteam/ai-model'
DEVKIT = Path('outputs/review/devkit.zip')
BACKUP = Path('outputs/b2-backup')
REPORT = Path('docs/b2/results')
PUBLIC = {'metrics.csv','strata.csv','paired.csv','paired.pdf','paired.png','quality.pdf','cuts.csv','by_model.csv',
          'seed_summary.csv','summary.md'} | {
    f'b{seed}_{table}.csv' for seed in [42,123,2026] for table in ['cells','joint']
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def settings():
    # Parse only resource IDs. Never source shell expressions or save credentials.
    text = Path('outputs/pod.env').read_text()
    def get(key):
        match = re.search(r'(?:^|\s)' + key + r'=([A-Za-z0-9]+)(?=\s|$)', text)
        require(match, 'Missing resource ID ' + key)
        return match[1]
    return get('RESEARCH_POD'), get('RESEARCH_VOLUME')


def describe(pid):
    d = api('pods/' + pid)
    return d.get('pod', d)


def check(pod, pid, volume, start):
    require(pod['id'] == pid and pod['startedAt'] == start and pod['status'] == 'RUNNING'
            and not pod['locked'] and 'stop' in pod['actions']
            and pod['mounts']['network'] == [{'path':'/workspace','volumeId':volume}],
            'Expected running unlocked Pod and original volume. No Pod start is supported.')


def deadline(pod):
    rate = float(pod['cost'])
    require(0 < rate <= 5, 'Unexpected GPU hourly rate')
    start = timestamp(pod['startedAt']).timestamp()
    until = start + min(6 * 3600, 36 / rate * 3600)
    if pod.get('stopAt'):
        until = min(until, timestamp(pod['stopAt']).timestamp())
    return int(until)


def schedule(pid, volume):
    pod = describe(pid)
    start = pod['startedAt']
    check(pod, pid, volume, start)
    until = deadline(pod)
    require(until > time.time() + 900, 'Insufficient time for a safe run')
    if not pod.get('stopAt') or timestamp(pod['stopAt']).timestamp() > until:
        iso = datetime.fromtimestamp(until, timezone.utc).isoformat().replace('+00:00','Z')
        api('pods/' + pid, 'PATCH', {'stopAt':iso})
    current = describe(pid)
    check(current, pid, volume, start)
    require(current.get('stopAt') and int(timestamp(current['stopAt']).timestamp()) == until,
            'Server stop time not verified')
    return current, until - 600


def ssh_args(pod):
    direct = pod['ssh']['direct']
    host = ipaddress.ip_address(direct['host'])
    port = int(direct['port'])
    require(0 < port < 65536, 'Invalid port')
    return ['ssh','-F','/dev/null','-o','IdentitiesOnly=yes','-o','PasswordAuthentication=no',
            '-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=15',
            '-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=accept-new',
            '-i',str(Path.home()/'.ssh/runpod_yolo'),'-p',str(port),'root@'+str(host)]


def remote(pod, command, **kwargs):
    return subprocess.run([*ssh_args(pod), 'set -eu; '+command], check=True,
                          stdout=kwargs.pop('stdout',subprocess.PIPE), **kwargs).stdout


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
    """, input=DEVKIT.read_bytes())
    remote(pod, f"""cd {RUN}
    mkdir -p data
    for path in .venv yolo11n.pt data/data_object_image_2 data/training data/metadata data/processed; do
      test -e {ORIGINAL}/$path
      test -L $path || ln -s {ORIGINAL}/$path $path
      test "$(readlink "$path")" = {ORIGINAL}/$path
    done
    if ! test -s state/complete; then
      PYTHONDONTWRITEBYTECODE=1 B2_DEADLINE={int(limit)} nohup bash scripts/b2_run.sh >>logs/driver.log 2>&1 </dev/null &
    fi
    """)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def required_artifacts():
    base = Path('experiments/b2')
    config = base/'config'
    files = {config/name for name in (
        'manifest.csv', 'train.yaml', 'split.json', 'near_test.txt', 'train_ids.txt',
        'val_ids.txt', 'test_ids.txt', 'dataset.yaml', 'train_data.yaml', 'source',
        'packages.txt', 'SHA256SUMS', 'VISUAL.sha256')}
    for model in ('a2', 'b42', 'b123', 'b2026'):
        files.add(config/(model+'.yaml'))
        files.update(base/model/name for name in (
            'predictions_val.pkl', 'predictions_test.pkl', 'overall_metrics.csv',
            'per_object_results.csv', 'experiment_config.yaml', 'inference_benchmark.csv',
            'overlap_metrics.csv', 'kitti.json', 'strata.csv', 'occlusion_metrics.csv',
            'failure_analysis.csv'))
        if model != 'a2':
            files.update(base/model/'full'/name for name in (
                'weights/best.pt', 'weights/last.pt', 'results.csv', 'assignment.csv'))
            files.update(base/model/'diagnostics'/(name+'.csv') for name in (
                'objects', 'val_grid', 'pairs', 'tal_replay', 'failure_counts',
                'untruncated', 'pair_recall'))
    return files


def verify(dest):
    listed = set()
    for line in (dest/'results.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        p = Path(name)
        require(not p.is_absolute() and '..' not in p.parts and p.parts[:2] == ('experiments','b2'),
                'Invalid artifact path')
        require(p not in listed and (dest/p).is_file(), 'Duplicate or missing '+name)
        require(sha(dest/p)==digest, 'Checksum mismatch '+name)
        listed.add(p)
    for p in sorted(required_artifacts()):
        require(p in listed and (dest/p).stat().st_size > 0, 'Missing or empty '+str(p))
        frozen = ROOT/'configs/b2'/p.name
        if p.parent.name == 'config' and frozen.is_file():
            require(sha(dest/p) == sha(frozen), 'Frozen config mismatch '+str(p))
    for name in PUBLIC:
        p = Path('experiments/b2/report')/name
        require(p in listed and 0 < (dest/p).stat().st_size < 5_000_000, 'Missing or oversized '+name)
    marker = dest/'state/complete'
    require(PUBLIC and marker.is_file() and marker.read_text().strip(), 'Incomplete backup')


def backup(pod):
    BACKUP.mkdir(parents=True, exist_ok=True)
    archive = BACKUP/'artifacts.tar'
    with archive.open('wb') as f:
        remote(pod, f'cd {RUN}; sha256sum --quiet -c results.sha256; '
                    'tar -cf - experiments/b2 state logs results.sha256', stdout=f)
    with tarfile.open(archive) as tar:
        for member in tar:
            require(member.isfile() or member.isdir(), 'Unexpected archive member')
            tar.extract(member, BACKUP, filter='data')
    verify(BACKUP)


def publish(revision):
    require(REPORT.resolve()==ROOT/REPORT, 'Unexpected report symlink')
    REPORT.mkdir(parents=True, exist_ok=True)
    files = []
    for name in sorted(PUBLIC):
        src, dst = BACKUP/'experiments/b2/report'/name, REPORT/name
        require(not dst.is_symlink() and (not dst.exists() or sha(src)==sha(dst)),
                'Will not replace prior results')
        if not dst.exists():
            shutil.copyfile(src,dst)
        files.append(str(dst))
    run('git','add','--',*files)
    if run('git','diff','--cached','--name-only','--',*files):
        require(run('git','rev-parse','HEAD')==revision, 'Source changed')
        run('git','commit','--only','-m','[exp] #25 - A2/B2 주행 분리 통계 및 검증 결과','--',*files)
    current = run('git','rev-parse','HEAD')
    run('git','push','origin','HEAD:refs/heads/experiment')
    require(run('git','ls-remote','origin','refs/heads/experiment').split()[0]==current,
            'Remote HEAD mismatch')
    run('gh','issue','comment','25','--repo',REPO,'--body',
        f'B2 산출물과 체크포인트 SHA-256 대조 완료. 실행 {revision}, 결과 {current}. docs/b2/results 참조.')


def monitor(pod, limit):
    consecutive = 0
    while time.time() < limit + 120:
        try:
            state = remote(pod, f"""cd {RUN}
                if test -f state/complete; then echo COMPLETE
                elif test -f state/failed; then echo FAILED
                else cat state/current 2>/dev/null || echo starting; fi""").decode().strip()
            elapsed = time.time()-timestamp(pod['startedAt']).timestamp()
            print(state, round(elapsed/3600,3), 'hours, $',round(elapsed*float(pod['cost'])/3600,3),flush=True)
            if state == 'COMPLETE':
                return
            require(state != 'FAILED', 'See remote state/failed and logs')
            consecutive = 0
        except subprocess.CalledProcessError:
            consecutive += 1
            if consecutive >= 5:
                raise
        time.sleep(45)
    raise TimeoutError('Deadline reached. Server stop remains scheduled.')


def stop(pod, volume):
    pid = pod['id']
    check(describe(pid),pid,volume,pod['startedAt'])
    api('pods/'+pid+'/action','POST',{'action':'stop'})
    for _ in range(30):
        time.sleep(5)
        if describe(pid)['status'] in ('STOPPED','EXITED'):
            print('Stop verified')
            return
    raise RuntimeError('Stop not confirmed')


def execute():
    require(BACKUP.resolve()==ROOT/BACKUP, 'Unexpected backup symlink')
    require(run('git','branch','--show-current')=='experiment', 'Expected experiment branch')
    require(run('git','remote','get-url','--push','origin')=='https://github.com/'+REPO+'.git',
            'Unexpected push destination')
    require(not run('git','status','--porcelain','--untracked-files=no'), 'Tracked changes present')
    pid, volume = settings()
    with Path('outputs/b2-controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        revision = run('git','rev-parse','HEAD')
        marker = Path('outputs/b2-source')
        if marker.exists():
            recorded = marker.read_text().strip()
            if recorded != revision:
                require(run('git','rev-parse','HEAD^')==recorded and
                        run('git','log','-1','--format=%s').startswith('[exp] #25'),
                        'Existing run is pinned to '+recorded)
            revision = recorded
        else:
            marker.write_text(revision)
        pod, limit = schedule(pid,volume)
        print('Server stop verified for',pod['stopAt'],flush=True)
        run('gh','auth','status','--hostname','github.com')
        deploy(pod,revision,limit)
        monitor(pod,limit)
        for attempt in range(3):
            try:
                backup(pod)
                break
            except (subprocess.CalledProcessError, tarfile.TarError):
                if attempt==2:
                    raise
                time.sleep(10)
        publish(revision)
        stop(pod,volume)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args=parser.parse_args()
    os.chdir(ROOT)
    require(sha(DEVKIT)=='ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1',
            'KITTI archive mismatch')
    if args.execute:
        execute()
    else:
        print('Offline only. Devkit hash OK. No network calls. Worker:',RUN)


if __name__=='__main__':
    main()
