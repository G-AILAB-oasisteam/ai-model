import os
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import b2_worker as w


def test_train_protocol():
    cfg=w.read(w.CFG/'train.yaml')
    assert cfg['training_seeds']==[42,123,2026]
    previous=w.read(w.ROOT/'configs/train.yaml')
    for key in ['epochs','batch','patience','lr0','lrf','optimizer','warmup_epochs','imgsz','weight_decay','momentum','save_period']:
        assert cfg['train'][key]==previous[key]
    assert cfg['train']['fraction']==1 and cfg['train']['split']=='val'


def test_private_loader(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'ROOT',tmp_path)
    monkeypatch.setattr(w,'WORK',tmp_path/'outputs/b2')
    monkeypatch.setattr(w,'CFG',tmp_path/'configs/b2')
    w.CFG.mkdir(parents=True)
    orig=Path('configs')
    for rel in ['baseline.yaml','baseline_finetuned.yaml','dataset.yaml','b2/train.yaml','b2/split.json']:
        (tmp_path/'configs'/rel).write_bytes((orig/rel).read_bytes())
    source=w.read(orig/'dataset.yaml')['paths']
    for key in ['raw_images_train','yolo_labels']:
        (tmp_path/source[key]).mkdir(parents=True)
    for fid,part in [('000001','train'),('000002','val')]:
        (w.CFG/(part+'_ids.txt')).write_text(fid)
        (tmp_path/source['raw_images_train']/(fid+'.png')).touch()
        (tmp_path/source['yolo_labels']/(fid+'.txt')).write_text('0 .5 .5 .1 .1')
    w.prepare()
    w.prepare()
    assert 'test' not in yaml.safe_load((w.WORK/'train_data.yaml').read_text())
    assert w.read(w.WORK/'a2.yaml')['coco_mapping']['car_class_id']==2
    assert w.read(w.WORK/'b42.yaml')['coco_mapping']['car_class_id']==0
    (w.WORK/'dataset/labels/train/000001.txt').write_text('wrong')
    with pytest.raises(RuntimeError,match='Incorrect training label'):
        w.prepare()


def test_worker_deadline_required():
    env=dict(os.environ)
    env.pop('B2_DEADLINE',None)
    result=subprocess.run(['bash','scripts/b2_run.sh'],capture_output=True,env=env,text=True)
    assert result.returncode and 'deadline' in result.stderr


def test_worker_offline_order_retry_and_resume(tmp_path):
    """Run real Bash orchestration in isolation with no GPU, network, or model."""
    import shutil
    import time
    bin_dir=tmp_path/'.venv/bin'
    bin_dir.mkdir(parents=True)
    for folder in ['scripts','outputs/b2','configs/b2']:
        (tmp_path/folder).mkdir(parents=True)
    shutil.copy('scripts/b2_run.sh',tmp_path/'scripts/b2_run.sh')
    for name in ['revision','configs/b2/manifest.csv','outputs/b2/train.yaml']:
        (tmp_path/name).write_text('test')
    tools={'flock':'exit 0','sleep':'exit 0','sha256sum':'exit 0',
           'timeout':'shift 3; exec "$@"',
           'python':'''echo "$*" >>calls
if [ "$2" = train ] && [ "$4" = 123 ] && [ ! -e interrupted ]; then
    touch interrupted
    exit 1
fi'''}
    for name,script in tools.items():
        cmd=bin_dir/name
        cmd.write_text('#!/bin/sh\n'+script+'\n')
        cmd.chmod(0o700)
    env=dict(os.environ,PATH=str(bin_dir)+os.pathsep+os.environ["PATH"],B2_DEADLINE=str(int(time.time())+600))
    def invoke():
        subprocess.run(['bash','scripts/b2_run.sh'],cwd=tmp_path,env=env,check=True)
    invoke()
    assert (tmp_path/'state/complete').stat().st_size>0
    calls=(tmp_path/'calls').read_text().splitlines()
    training=[line.split()[-1] for line in calls if ' train --seed ' in line]
    assert training==['42','123','123','2026']
    assert sum('scripts/b2_kitti.py' in line for line in calls)==4
    assert calls[-1]=='scripts/b2_stats.py'
    invoke()
    assert (tmp_path/'calls').read_text().splitlines()==calls
