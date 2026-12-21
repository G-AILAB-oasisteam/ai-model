"""Frozen B diagnostics. TAL is a checkpoint replay, never a training trace.
Val grid is descriptive only. Test uses fixed B operating point.
"""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.tal import TaskAlignedAssigner

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.yolo11_baseline import YoloBaseline
from src.evaluation.matching import iou_matrix, match_one_to_one
from src.evaluation.overlap_evaluation import bin_label


class Replay(TaskAlignedAssigner):
    def select_highest_overlaps(self, mask_pos, *args, **kwargs):
        before = mask_pos.bool().clone()
        result = super().select_highest_overlaps(mask_pos, *args, **kwargs)
        shared = before.sum(1, keepdim=True) > 1
        self.counts = torch.stack([before.sum(2), (shared & before).sum(2),
                                   result[2].bool().sum(2)], -1)[0].cpu().numpy()
        return result


def replay(head, raw, gt, hw):
    h, w = hw
    gain = 640 / max(h, w)
    pad = [round((640 - round(v * gain)) / 2 - .1) for v in (w, h)]
    boxes = raw.new_tensor(gt * gain + pad * 2)[None]
    labels = boxes[..., :1].new_zeros((1, len(gt), 1))
    tal = Replay(topk=10, num_classes=1, alpha=.5, beta=6., stride=head.stride.tolist())
    tal(raw[:, 4:].transpose(1, 2), ops.xywh2xyxy(raw[:, :4].transpose(1, 2)),
        (head.anchors * head.strides).T, labels, boxes, torch.ones_like(labels).bool())
    return tal.counts


def diagnose(iou, scores, post_iou, hit, uncapped=None):
    qualified = scores[iou >= .5]
    best = qualified.max(initial=0.)
    overlap = iou[scores >= .25].max(initial=0.)
    if hit:
        reason = 'hit'
    elif post_iou.max(initial=0.) >= .5:
        reason = 'matching_competition'
    elif best >= .25:
        reason = 'nms_or_max_det' if uncapped is None else (
            'max_det' if uncapped.max(initial=0.) >= .5 else 'nms_suppression')
    elif best >= .001:
        reason = 'low_score'
    elif overlap >= .1:
        reason = 'localization'
    else:
        reason = 'no_support'
    return dict(reason=reason, best_iou_any=iou.max(initial=0.), best_score_iou50=best, best_iou_conf25=overlap,
                pre_count=int(((iou >= .5) & (scores >= .25)).sum()),
                post_count=int((post_iou >= .5).sum()))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-config',type=Path,default=ROOT/'configs/dataset.yaml')
    p.add_argument('--weights', required=True)
    p.add_argument('--device', default='0')
    p.add_argument('--out', type=Path, default=ROOT/'experiments/diagnostics')
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model = YoloBaseline(args.weights, 640, 'cuda:'+args.device if args.device.isdigit() else args.device)
    assert len(model.names) == 1
    paths = yaml.safe_load(args.dataset_config.read_text())['paths']
    meta = pd.read_csv(ROOT/paths['metadata_csv'], dtype={'image_id': str})
    coords = ['x1','y1','x2','y2']
    rows, pairs, grid = [], [], []
    examples = set()
    for split in ['val','test']:
        ids = (ROOT/paths['splits_dir']/f'{split}_ids.txt').read_text().split()
        for fid in ids:
            frame = meta[meta.image_id == fid]
            cars = frame[frame.type == 'Car']
            gt = cars[coords].to_numpy()
            ignore = frame[frame.type.isin(['Van','DontCare'])][coords].to_numpy()
            x, hw, im = model.preprocess(str(ROOT/paths['raw_images_train']/f'{fid}.png'))
            raw = model.forward_raw(x)
            if split == 'test' and len(gt):
                counts = replay(model.net.model[-1], raw, gt, hw)
            raw = raw.cpu()
            for threshold in ([.5,.6,.7,.8,.9] if split == 'val' else [.7]):
                uncapped = non_max_suppression(raw.clone(), .01, threshold, max_det=raw.shape[-1])[0]
                post = uncapped[:300]
                boxes = ops.scale_boxes((640,640), post[:,:4].clone(), hw).numpy()
                scores = post[:,4].numpy()
                for conf in ([.05,.1,.25,.4,.5,.75] if split == 'val' else [.25]):
                    keep = scores >= conf
                    pred = boxes[keep]
                    match = match_one_to_one(pred, scores[keep], gt, ignore)
                    hits = match['gt_match_pred'] >= 0
                    if split == 'val':
                        grid.append(dict(conf=conf,nms=threshold,tp=hits.sum(),
                                         fp=len(match['fp_idx']),fn=(~hits).sum()))
            if split == 'val' or not len(gt):
                continue
            candidates = raw[0].T
            candidates = candidates[candidates[:,4] >= .001]
            pre = ops.scale_boxes((640,640), ops.xywh2xyxy(candidates[:,:4]), hw).numpy()
            before, after = iou_matrix(gt, pre), iou_matrix(gt, pred)
            full = uncapped[uncapped[:,4]>=.25,:4].clone()
            full_iou = iou_matrix(gt, ops.scale_boxes((640,640),full,hw).numpy())
            mutual = iou_matrix(gt, gt)
            for i,j in combinations(range(len(gt)),2):
                pairs.append(dict(image_id=fid, a=cars.iloc[i].object_idx, b=cars.iloc[j].object_idx,
                                  overlap=bin_label(mutual[i,j]), both=int(hits[i] and hits[j])))
            for i, car in enumerate(cars.itertuples()):
                d = diagnose(before[i], candidates[:,4].numpy(), after[i], hits[i], full_iou[i])
                rows.append(dict(image_id=fid, object_idx=car.object_idx, occlusion=car.occlusion,
                                 truncation=car.truncation, detected=int(hits[i]), tal_before=counts[i,0],
                                 tal_shared=counts[i,1], tal_after=counts[i,2], **d))
                if not hits[i] and d['reason'] not in examples:
                    examples.add(d['reason'])
                    img = im.copy()
                    for box in pred:
                        cv2.rectangle(img, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), (0,255,0), 2)
                    cv2.rectangle(img, tuple(gt[i,:2].astype(int)), tuple(gt[i,2:].astype(int)), (0,0,255), 2)
                    assert cv2.imwrite(str(out/f"{d['reason']}_{fid}_{car.object_idx}.png"), img)
    g = pd.DataFrame(grid).groupby(['conf','nms']).sum()
    g['f1'] = 2*g.tp/(2*g.tp+g.fp+g.fn)
    g.to_csv(out/'val_grid.csv')
    objects = pd.DataFrame(rows)
    objects.to_csv(out/'objects.csv', index=False)
    objects.groupby(['occlusion','reason']).size().to_csv(out/'failure_counts.csv')
    objects[objects.truncation == 0].groupby('occlusion').detected.agg(['size','mean']).to_csv(out/'untruncated.csv')
    objects.groupby(['occlusion', (objects.tal_shared > 0).rename('conflict')]).detected.agg(
        ['size','mean']).to_csv(out/'tal_replay.csv')
    pair = pd.DataFrame(pairs)
    pair.to_csv(out/'pairs.csv',index=False)
    pair.groupby('overlap').both.agg(['size','mean']).to_csv(out/'pair_recall.csv')


if __name__ == '__main__':
    main()
