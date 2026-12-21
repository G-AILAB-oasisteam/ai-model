from scripts.d_check import audit


def test_models():
    results=audit()
    assert results['f1']==results['f2']


def test_trainer_coco_remap_and_strict_resume():
    from types import SimpleNamespace
    from copy import deepcopy
    import torch
    from ultralytics import YOLO
    from src.models.d_fusion import FusionTrainer
    coco=YOLO('yolo11n.pt').model
    original=None
    for variant in ['f1','f2']:
        trainer=object.__new__(FusionTrainer)
        trainer.data=dict(nc=1,channels=3,names={0:'Car'})
        trainer.args=SimpleNamespace(name=variant+'_42')
        torch.manual_seed(42)
        net=trainer.get_model(deepcopy(coco.yaml),coco,False)
        if original is None:
            original=deepcopy(net.state_dict())
        assert all(torch.equal(v,original[k]) for k,v in net.state_dict().items())
        assert torch.equal(net.model[23].cv3[0][-1].weight,coco.model[23].cv3[0][-1].weight[2:3])
        resumed=trainer.get_model(deepcopy(net.yaml),net,False)
        assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in net.state_dict().items())
