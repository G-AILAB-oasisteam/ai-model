"""Read-only replay of trusted local B2 caches. No C model is tested here."""
from collections import Counter
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.b2_launch import verify, sha
from scripts.b2_stats import adjusted, HEIGHTS, MODELS
from src.evaluation.matching import match_one_to_one, iou_matrix
from src.evaluation.metrics import pr_curve_and_ap

ARCHIVE = ROOT/'outputs/b2-backup'
REPORT = ROOT/'docs/b2/results'
CFG = ROOT/'configs/b2'


def check(flag, message):
    if not flag:
        raise ValueError(message)


def frame_reasons(pre, score, post, detected):
    """Reconstruct mutually exclusive labels from the stored capped predictions."""
    for i, hit in enumerate(detected):
        valid = pre[i] >= .5
        if hit:
            yield 'hit'
        elif (post[i] >= .5).any():
            yield 'matching_competition'
        elif (score[valid] >= .25).any():
            yield 'nms_suppression'
        elif (score[valid] >= .001).any():
            yield 'low_score'
        elif (pre[i, score >= .25] >= .1).any():
            yield 'localization'
        else:
            yield 'no_support'


def audit(model, targets, row):
    path = ARCHIVE/'experiments/b2'/model
    result = {}
    for split in ['val', 'test']:
        ids = (CFG/f'{split}_ids.txt').read_text().split()
        with (path/f'predictions_{split}.pkl').open('rb') as f:
            cache = pickle.load(f)
        check(len(cache) == len(ids) and set(cache) == set(ids), 'prediction coverage')
        result[split] = dict(images=len(ids))
        for key in ['cand', 'car']:
            for p in cache.values():
                s, boxes = p[key+'_conf'], p[key+'_boxes']
                check(boxes.shape == (len(s), 4) and np.isfinite(boxes).all()
                      and ((s >= 0) & (s <= 1)).all(), 'invalid predictions')
            result[split][key] = sum(len(p[key+'_conf']) for p in cache.values())
    hits, scores, by_iou = [], [[] for _ in range(10)], [[] for _ in range(10)]
    fp = 0
    for fid in ids:
        p = cache[fid]
        keys, gt, ignore, occ, height = targets[fid]
        sc = p['car_conf'].astype(float)
        boxes = p['car_boxes'].astype(float)
        for j in range(10):
            lab = match_one_to_one(boxes, sc, gt, ignore, (50+5*j)/100, .5)['pred_label']
            scores[j].extend(sc[lab != 'ignore'])
            by_iou[j].extend(lab[lab != 'ignore'] == 'tp')
        op = sc >= .25
        match = match_one_to_one(boxes[op], sc[op], gt, ignore)
        fp += len(match['fp_idx'])
        detected = match['gt_match_pred'] >= 0
        pre = iou_matrix(gt, p['cand_boxes'])
        post = iou_matrix(gt, boxes[op])
        reasons = frame_reasons(pre, p['cand_conf'], post, detected)
        for i, reason in enumerate(reasons):
            hits.append((fid, keys[i], bool(detected[i]), reason, pre[i].max(initial=0),
                         occ[i], height[i]))
    x = pd.DataFrame(hits, columns=['image_id','object_idx','detected','reason','best','occ','h'])
    tp, n = int(x.detected.sum()), len(x)
    ap = [pr_curve_and_ap(s, labels, n)[2] for s,labels in zip(scores,by_iou)]
    result['fixed'] = dict(TP=tp, FP=fp, FN=n-tp, precision=tp/(tp+fp), recall=tp/n,
                           AP50=ap[0], AP75=ap[5], mAP50_95=np.mean(ap),
                           L2_recall=x.loc[x.occ == 2,'detected'].mean(),
                           small_L2_recall=x.loc[(x.occ == 2)&(x.h < 40),'detected'].mean())
    for k, v in result['fixed'].items():
        check(abs(v-row[k]) <= .000050001, f'{model} {k} {v} vs {row[k]}')
    if model != 'a2':
        diag = pd.read_csv(path/'diagnostics/objects.csv', dtype={'image_id':str})
        z = x.merge(diag, on=['image_id','object_idx'], suffixes=['','_diag'], validate='1:1')
        check(len(z)==len(x)==len(diag) and (z.reason==z.reason_diag).all()
              and (z.detected==z.detected_diag).all(), 'diagnostic mismatch')
        z['height'] = pd.cut(z.h, HEIGHTS, right=False)
        z['conflict'] = z.tal_shared > 0
        z['miss'] = ~z.detected
        raw, adj, _ = adjusted(z[z.occ==2])
        low70 = int(((z.reason=='low_score') & (z.best>=.7)).sum())
        result.update(reasons=dict(Counter(z.reason)), low_with_iou70=low70,
                      conflict_gap_raw=raw, conflict_gap_adjusted=adj)
        for k in ['low_with_iou70','conflict_gap_raw','conflict_gap_adjusted']:
            check(np.isclose(result[k],row[k]), k)
    return result


def main():
    verify(ARCHIVE)
    for line in (CFG/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        check(sha(ROOT/name)==digest, name)
    for f in (ARCHIVE/'experiments/b2/report').iterdir():
        if f.is_file() and (REPORT/f.name).exists():
            check(sha(f)==sha(REPORT/f.name), f.name)
    manifest = pd.read_csv(CFG/'manifest.csv', dtype={'image_id':str})
    check(manifest.groupby('drive').split.nunique().max()==1, 'drive overlap')
    meta = pd.read_csv(ROOT/'data/metadata/objects_metadata.csv',dtype={'image_id':str})
    targets = {}
    xy = ['x1','y1','x2','y2']
    for fid, g in meta[meta.image_id.isin(manifest.loc[manifest.split=='test','image_id'])].groupby('image_id'):
        car = g[g.type=='Car']
        targets[fid] = (car.object_idx.values, car[xy].values,
                        g[g.type.isin(['Van','DontCare'])][xy].values,
                        car.occlusion.values, (car.y2-car.y1).values)
    table = pd.read_csv(REPORT/'by_model.csv').set_index('model')
    models = {m:audit(m,targets,table.loc[m]) for m in MODELS}
    total = sum((Counter(models[m]['reasons']) for m in MODELS[1:]), Counter())
    total.pop('hit')
    out = dict(verified=len((ARCHIVE/'results.sha256').read_text().splitlines()), models=models,
               misses=dict(total), low_with_iou70=sum(models[m]['low_with_iou70'] for m in MODELS[1:]))
    (ROOT/'docs/c/audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['verified'], total, out['low_with_iou70'])


if __name__ == '__main__':
    main()
