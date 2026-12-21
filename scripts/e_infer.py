"""Local FP32 inference only, frozen B2 Validation."""
from pathlib import Path
import hashlib
import pickle
import time
import json
import torch
import pandas as pd
from src.models.yolo11_baseline import YoloBaseline
from src.analysis.pre_post_nms import extract

OUT = Path('outputs/e')
SIZES = (640, 800, 960)
SEEDS = (42, 123, 2026)


def verify(path, ref):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref:
        raise ValueError(path)


def weights(seed):
    name = f'b{seed}/full/weights/best.pt'
    path = Path('outputs/b2-backup/experiments/b2') / name
    digest, = [line.split()[0] for line in Path('configs/d/b2.sha256').read_text().splitlines()
               if line.endswith('/'+name)]
    verify(path, digest)
    return path


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    for line in Path('configs/b2/SHA256SUMS').read_text().splitlines():
        digest, path = line.split()
        if path.endswith(('manifest.csv','val_ids.txt')):
            verify(Path(path), digest)
    val = pd.read_csv('configs/b2/manifest.csv', dtype={'image_id':str}).query("split=='val'")
    assert list(val.image_id) == Path('configs/b2/val_ids.txt').read_text().split()
    paths = {}
    for r in val.itertuples():
        p = Path('data/data_object_image_2/training/image_2') / (r.image_id+'.png')
        verify(p, r.sha256)
        paths[r.image_id] = str(p)
    print('verified',len(paths))
    for seed in SEEDS:
        for size in SIZES:
            dst = OUT / f'{seed}_{size}.pkl'
            if dst.exists():
                continue
            net = YoloBaseline(str(weights(seed)), size, 'cpu')
            stats = net.model_stats()
            print(seed,size,stats)
            preds = {}
            t = time.monotonic()
            for fid, path in paths.items():
                p = extract(net,path,[0],0)
                preds[fid] = dict(car_boxes=p['post_boxes'], car_conf=p['post_conf'])
                if len(preds)%200 == 0:
                    print(seed,size,len(preds),round(time.monotonic()-t,2))
            stats.update(seconds=time.monotonic()-t, torch=str(torch.__version__))
            dst.with_suffix('.json').write_text(json.dumps(stats))
            dst.with_suffix('.tmp').write_bytes(pickle.dumps(preds))
            dst.with_suffix('.tmp').replace(dst)


if __name__ == '__main__':
    main()
