from pathlib import Path
from unittest.mock import Mock
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import b2_launch as b


def pod():
    return dict(id='id',status='RUNNING',startedAt='2026-12-20T00:00:00Z',
                mounts={'network':[{'path':'/workspace','volumeId':'vol'}]},
                ssh={'direct':{'host':'192.0.2.2','port':22}},
                actions=['stop'],cost=.89,locked=False)


def test_b2_schedule(monkeypatch):
    p=pod()
    monkeypatch.setattr(b.time,'time',lambda:b.timestamp(p['startedAt']).timestamp()+60)
    mock=Mock(side_effect=[p,None,dict(p,stopAt='2026-12-20T06:00:00Z')])
    monkeypatch.setattr(b,'api',mock)
    assert b.schedule('id','vol')[1]==b.deadline(p)-600
    assert mock.call_args_list[1].args==('pods/id','PATCH',{'stopAt':'2026-12-20T06:00:00Z'})
    assert '/dev/null' in b.ssh_args(p)
    earlier=dict(p,stopAt='2026-12-20T04:00:00Z')
    assert b.deadline(earlier)==b.deadline(p)-7200


def test_refuse_wrong_pod(monkeypatch):
    mock=Mock(return_value=pod())
    monkeypatch.setattr(b,'api',mock)
    with pytest.raises(RuntimeError):
        b.schedule('id','wrong')
    assert mock.call_count==1
    with pytest.raises(RuntimeError):
        b.stop(dict(pod(),startedAt='different'),'vol')
    assert mock.call_count==2


@pytest.fixture
def backup_files(tmp_path):
    dest=tmp_path/'experiments/b2'
    (tmp_path/'state').mkdir()
    (tmp_path/'state/complete').write_text('done')
    files=[dest/'report'/x for x in b.PUBLIC]
    files.extend(tmp_path/p for p in sorted(b.required_artifacts()))
    for p in files:
        p.parent.mkdir(parents=True,exist_ok=True)
        frozen=b.ROOT/'configs/b2'/p.name
        p.write_bytes(frozen.read_bytes() if p.parent.name=='config' and frozen.is_file() else b'ok')
    return files


def manifest(tmp_path, files):
    sums=tmp_path/'results.sha256'
    sums.write_text(''.join(f'{b.sha(p)}  {p.relative_to(tmp_path)}\n' for p in files))
    return sums


@pytest.mark.parametrize('case', ['omitted', 'empty', 'stale', 'duplicate', 'marker'])
def test_incomplete_backup(tmp_path, backup_files, case):
    base=tmp_path/'experiments/b2'
    pred=base/'b123/predictions_test.pkl'
    if case=='omitted':
        backup_files.remove(pred)
        pred.unlink()
    elif case=='empty':
        (base/'b42/diagnostics/objects.csv').write_bytes(b'')
    elif case=='stale':
        (base/'config/manifest.csv').write_bytes(b'wrong')
    elif case=='duplicate':
        backup_files.append(pred)
    else:
        (tmp_path/'state/complete').write_bytes(b'')
    manifest(tmp_path, backup_files)
    with pytest.raises(RuntimeError):
        b.verify(tmp_path)


def test_backup_integrity(tmp_path, backup_files):
    files=backup_files
    sums=manifest(tmp_path, files)
    b.verify(tmp_path)
    files[-1].write_bytes(b'bad')
    with pytest.raises(RuntimeError):
        b.verify(tmp_path)
    sums.write_text('abc  ../outside')
    with pytest.raises(RuntimeError):
        b.verify(tmp_path)


def test_stop_only_after_verified_backup(monkeypatch):
    monkeypatch.setattr(b,'settings',lambda:('id','vol'))
    mock=Mock(side_effect=[pod(),None,dict(pod(),status='EXITED')])
    monkeypatch.setattr(b,'api',mock)
    monkeypatch.setattr(b.time,'sleep',lambda t:None)
    b.stop(pod(),'vol')
    assert mock.call_args_list[1].args==('pods/id/action','POST',{'action':'stop'})


def test_offline(monkeypatch):
    monkeypatch.setattr(sys,'argv',['b2_launch'])
    monkeypatch.setattr(b,'api',Mock(side_effect=AssertionError))
    monkeypatch.setattr(b,'sha',lambda p:'ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1')
    b.main()


def test_backup_failure_blocks_publication_and_stop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'outputs').mkdir()
    monkeypatch.setattr(b,'ROOT',tmp_path)
    monkeypatch.setattr(b,'settings',lambda:('id','vol'))
    monkeypatch.setattr(b,'run',Mock(side_effect=[
        'experiment','https://github.com/'+b.REPO+'.git','', 'a'*40, 'ok']))
    monkeypatch.setattr(b,'schedule',lambda *_:(dict(pod(),stopAt='scheduled'),123))
    for name in ['deploy','monitor','publish','stop']:
        monkeypatch.setattr(b,name,Mock())
    monkeypatch.setattr(b,'backup',Mock(side_effect=RuntimeError('Checksum mismatch')))
    with pytest.raises(RuntimeError,match='Checksum mismatch'):
        b.execute()
    b.publish.assert_not_called()
    b.stop.assert_not_called()


def test_deploy_no_legacy_writes(monkeypatch):
    calls=Mock()
    monkeypatch.setattr(b,'remote',calls)
    monkeypatch.setattr(b.subprocess,'check_output',Mock(return_value=b'archive'))
    monkeypatch.setattr(Path,'read_bytes',lambda _:b'kit')
    b.deploy(pod(),'0'*40,123)
    launch=calls.call_args_list[-1].args[1]
    assert 'B2_DEADLINE=123' in launch
    assert 'nohup bash scripts/b2_run.sh' in launch
    assert 'ln -s /workspace/ai-model/$path $path' in launch
    assert 'data/splits' not in launch
