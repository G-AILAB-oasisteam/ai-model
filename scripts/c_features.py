"""CPU only. Validation candidates, no fit or test scoring."""
from pathlib import Path
from time import perf_counter
import math
import cv2
import pandas as pd
import torch
from torch import nn
from torchvision.ops import box_iou, box_convert

OUT = Path("docs/c")


def dispersion(logits):
    p = logits.softmax(-1)
    bins = torch.arange(p.shape[-1], device=p.device)
    mu = (p * bins).sum(-1, keepdim=True)
    var = (p * (bins - mu).square()).sum(-1)
    r = mu.squeeze(-1).frac()
    return torch.stack((-(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(p.shape[-1]),
                        var, (var - r * (1-r)).clamp_min(0)), -1)


def fusion(step):
    return nn.Sequential(nn.Conv2d(64, 64, 3, step, 1, groups=64, bias=False),
                         nn.Conv2d(64, 64, 1, bias=False))


def profile(net):
    shapes = {}
    def capture(module, inputs, result):
        shapes[module.i] = tuple(result.shape)
    hooks = [net.model[i].register_forward_hook(capture) for i in (2, 4, 6, 10, 16, 19, 22)]
    y, raw = net(torch.zeros(1, 3, 640, 640))
    for h in hooks:
        h.remove()
    assert raw['boxes'].shape == (1, 64, 8400) and y.shape == (1, 5, 8400)
    rows = []
    for name, idx, step in [('F1', 2, 2), ('F2', 16, 1)]:
        x = torch.randn(*shapes[idx])
        skip = torch.randn(*shapes[16])
        layer = fusion(step).eval()
        assert (skip + layer(x)).shape == skip.shape
        times = []
        for _ in range(110):
            t = perf_counter()
            _ = skip + layer(x)
            times.append(1000*(perf_counter()-t))
        n = sum(p.numel() for p in layer.parameters())
        rows.append(dict(model=name, input=str(shapes[idx]), delta_params=n,
                         delta_conv_flops=2*n*80**2, cpu_ms=pd.Series(times[10:]).median(),
                         input_fp16_MiB=x.numel()*2/2**20))
    print(shapes, flush=True)
    pd.DataFrame(rows).to_csv(OUT/'features_profile.csv', index=False)


@torch.inference_mode()
def main():
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    torch.set_num_threads(2)
    torch.manual_seed(42)
    ids = sorted(Path('configs/b2/val_ids.txt').read_text().split())[::8]
    gt = pd.read_csv('data/metadata/objects_metadata.csv', dtype={'image_id': str})
    gt = gt[(gt.type == 'Car') & gt.image_id.isin(ids)]
    rows = []
    for seed in (42, 123, 2026):
        net = YOLO(f'outputs/b2-backup/experiments/b2/b{seed}/full/weights/best.pt').model.cpu().float().eval()
        if seed == 42:
            profile(net)
        records = []
        for fid in ids:
            img = cv2.imread(f'data/data_object_image_2/training/image_2/{fid}.png')
            h, w = img.shape[:2]
            scale = 640 / max(h, w)
            pads = [round((640-round(k*scale))/2-.1) for k in (w, h)]
            x = LetterBox((640,640), auto=False)(image=img)
            pred, raw = net(torch.tensor(x[:,:,::-1].copy()).permute(2,0,1)[None].float()/255)
            score = pred[0,4]
            keep = score >= .01
            if not keep.any():
                continue
            boxes = box_convert(pred[0,:4,keep].T, 'cxcywh', 'xyxy')
            target = torch.tensor(gt.loc[gt.image_id==fid, ['x1','y1','x2','y2']].values).float()*scale + torch.tensor(pads*2)
            best = box_iou(boxes, target).amax(1) if len(target) else torch.zeros(len(boxes))
            d = dispersion(raw['boxes'][0,:,keep].T.reshape(-1,4,16)).mean(1)
            records.append(torch.cat((score[keep,None],best[:,None],d),1))
        df = pd.DataFrame(torch.cat(records).numpy(), columns=['conf','iou','entropy','variance','excess'])
        for key, sub in df.groupby(pd.cut(df.conf,[0,.1,.25,.5,1],right=False),observed=True):
            row = dict(seed=seed,images=len(ids),bin=str(key),n=len(sub),mean_iou=sub.iou.mean())
            for col in ('conf','entropy','variance','excess'):
                row[col+'_rho'] = sub[col].rank().corr(sub.iou.rank())
            rows.append(row)
        print(seed,len(df),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'features_uncertainty.csv', index=False)


if __name__ == '__main__':
    main()
