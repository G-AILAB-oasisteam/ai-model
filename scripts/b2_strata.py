"""Custom strata. Retain images without Car GT for AP false positives."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.occlusion_evaluation import per_level_ap
from src.analysis.size_occlusion import HEIGHT_BINS
from src.evaluation.overlap_evaluation import bin_label
from src.evaluation.matching import pairwise_iou

BASE=Path('experiments/b2')
MODELS=('a2','b42','b123','b2026')


def stratify(path, manifest, meta):
    pred=pickle.loads((path/'predictions_test.pkl').read_bytes())
    obj=pd.read_csv(path/'per_object_results.csv',dtype={'image_id':str}).set_index(['image_id','gt_id'])
    if not obj.index.is_unique:
        raise ValueError("Duplicate GT key")
    if set(pred)!=set(manifest.index):
        raise ValueError('Cache vs test ID mismatch')
    frames={k:v for k,v in meta.groupby('image_id')}
    truth=[]
    pair_drives={}
    coords=['x1','y1','x2','y2']
    for fid in manifest.index:
        rows=frames.get(fid,meta.iloc[:0])
        cars=rows[rows.type=='Car']
        ignored=rows[rows.type.isin(['Van','DontCare'])]
        p=pred[fid]
        if len(cars)>1:
            values=pairwise_iou(cars[coords].values)
            for iou in values[np.triu_indices(len(cars),1)]:
                pair_drives.setdefault(bin_label(iou),set()).add(manifest.at[fid,'drive'])
        truth.append(dict(car_boxes=cars[coords].to_numpy(float), ignore_boxes=ignored[coords].to_numpy(float),
                          pred_boxes=p['car_boxes'],pred_scores=p['car_conf'],cars=cars))
    if sum(len(r['cars']) for r in truth)!=len(obj):
        raise ValueError('GT count mismatch')
    rows=[]
    def group(kind,label,fn):
        mask=fn(obj)
        subset=obj[mask]
        for im in truth:
            im['car_occ']=np.asarray(fn(im['cars']),dtype=int)
        result=per_level_ap(truth,1)
        if result['gt_count']!=len(subset):
            raise ValueError('Inconsistent strata')
        n=len(subset)
        drives=manifest.loc[subset.index.get_level_values(0),'drive'].nunique()
        rows.append(dict(model=path.name,kind=kind,group=label,gt=n,drives=drives,
                         sparse=n<50 or drives<10,TP=int(subset.detected.sum()),
                         recall=subset.detected.mean(),AP50=result['ap50']))
    for i in range(4):
        group('occlusion',f'L{i}',lambda x:x.occlusion==i)
        for lo,hi,label in HEIGHT_BINS:
            group('size_occ',label+f'_L{i}',lambda x:(x.occlusion==i)&(x.bbox_h>=lo)&(x.bbox_h<hi))
    group('truncation','0',lambda x:x.truncation==0)
    for lo,hi in [(0,.15),(.15,.30),(.30,.50),(.50,1)]:
        group('truncation',f'({lo},{hi}]',lambda x:(x.truncation>lo)&(x.truncation<=hi))
    for rec in pd.read_csv(path/'overlap_metrics.csv').itertuples():
        n_drive=len(pair_drives.get(rec.iou_bin,set()))
        rows.append(dict(model=path.name,drives=n_drive,kind='pair',group=rec.iou_bin,gt=rec.pairs,TP=rec.both_detected,
                         recall=rec.overlap_pair_recall,sparse=rec.pairs<50 or n_drive<10))
    pd.DataFrame(rows).to_csv(path/'strata.csv',index=False)


def compile_tables():
    all_rows=[]
    for m in MODELS:
        path=BASE/m
        k=json.loads((path/'kitti.json').read_text())
        row=pd.read_csv(path/'overall_metrics.csv').iloc[0].to_dict()
        row.update(pd.read_csv(path/'inference_benchmark.csv').select_dtypes('number').iloc[0].to_dict())
        row.update({'R40_'+level:k[level] for level in ['easy','moderate','hard']})
        all_rows.append(row)
    table=pd.DataFrame(all_rows,index=MODELS)
    report=BASE/'report'
    report.mkdir(exist_ok=True)
    table.loc['B_mean']=table.loc[list(MODELS[1:])].mean()
    table.loc['B_sd']=table.loc[list(MODELS[1:])].std()
    table.to_csv(report/'metrics.csv',index_label='model')
    cells=pd.concat([pd.read_csv(BASE/m/'strata.csv') for m in MODELS])
    grouped=cells[cells.model!='a2'].groupby(['kind','group'])
    stats=[]
    for op in ['mean','std']:
        frame=grouped[['TP','recall','AP50']].agg(op).join(grouped[['gt','drives','sparse']].first())
        stats.append(frame.reset_index().assign(model='B_'+op))
    pd.concat([cells,*stats]).to_csv(report/'strata.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS)
    args=p.parse_args()
    if args.model:
        ref=pd.read_csv('configs/b2/manifest.csv',dtype={'image_id':str}).set_index('image_id')
        meta=pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
        stratify(BASE/args.model,ref[ref.split=='test'],meta)
    else:
        compile_tables()
