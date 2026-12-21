"""F1/F2 for the pinned Ultralytics YOLO11n single-class trainer."""
import torch
from torch import nn
from ultralytics.models.yolo.detect.train import DetectionTrainer


class Residual(nn.Module):
    def __init__(self, original, variant):
        super().__init__()
        if variant not in ('f1','f2') or original.f != -1 or original.i != 16:
            raise ValueError('Expected layer 16 of YOLO11n')
        self.base = original
        self.variant = variant
        self.i, self.f, self.type = 16, ([-1,2] if variant=='f1' else -1), 'Residual'
        self.branch = nn.Sequential(
            nn.Conv2d(64,64,3,2 if variant=='f1' else 1,1,groups=64,bias=False),
            nn.Conv2d(64,64,1,bias=False))
        nn.init.zeros_(self.branch[1].weight)
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self,x):
        if self.variant=='f1':
            main, source = x
            return self.base(main) + self.branch(source)
        y = self.base(x)
        return y + self.branch(y)


def install(net,variant):
    net.model[16] = Residual(net.model[16],variant)
    if variant=='f1':
        net.save = sorted(set(net.save)|{2})
    return net


class FusionTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        variant=self.args.name.split('_')[0]
        if variant not in ('f1','f2'):
            raise ValueError('Use f1_SEED or f2_SEED')
        if weights is not None and isinstance(weights.model[16],Residual):
            if weights.model[16].variant!=variant:
                raise ValueError('Incorrect checkpoint variant')
            model=install(super().get_model(cfg,weights,verbose),variant)
            model.load_state_dict(weights.float().state_dict(),strict=True)
            return model
        if weights is None:
            raise ValueError('COCO weights required')
        return install(super().get_model(cfg,weights,verbose),variant)
