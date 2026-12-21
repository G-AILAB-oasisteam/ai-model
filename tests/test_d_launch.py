from unittest.mock import Mock
import pytest
from scripts import d_launch as d


def test_budget():
    p=dict(startedAt='2026-01-01T00:00:00Z',cost=.89)
    start=d.timestamp(p['startedAt']).timestamp()
    assert d.deadline(p)-start==21600
    assert d.deadline(dict(p,cost=2))-start==17100
    assert d.deadline(dict(p,stopAt='2026-01-01T01:00:00Z'))-start==3600
    with pytest.raises(RuntimeError):
        d.deadline(dict(p,cost=0))


def test_reject_incomplete(tmp_path):
    (tmp_path/'results.sha256').write_text('')
    with pytest.raises(RuntimeError,match='Missing'):
        d.verify(tmp_path,'abc')


def test_no_charge_insufficient_balance(monkeypatch):
    pod=dict(id='p',gpu=dict(id='NVIDIA GeForce RTX 4090',count=1),
             mounts=dict(network=[dict(path='/workspace',volumeId='v')]),locked=False,cost=.89)
    monkeypatch.setattr(d,'describe',lambda _:pod)
    mock=Mock(return_value=dict(billingMode='PREPAID',balanceAmount=0))
    monkeypatch.setattr(d,'api',mock)
    with pytest.raises(RuntimeError,match='Budget'):
        d.start_existing('p','v',True)
    mock.assert_called_once_with('billing/balance')
