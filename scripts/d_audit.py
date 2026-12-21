"""Independent local verification and post-hoc seed × drive sensitivity."""
from pathlib import Path
import sys,json,pickle,hashlib,re
import numpy as np
import pandas as pd
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.d_eval import evaluate,targets
from scripts.d_kitti import valid_for_kitti
from scripts.d_launch import MODELS,FILES,verify

ROOT=Path('outputs/d-backup')
BASE=ROOT/'experiments/d'
REPORT=Path('docs/d/results')


def crossed(d,n=10000):
    d=d[d['mode']=='budget']
    rng=np.random.default_rng(2026)
    drives=rng.multinomial(21,np.ones(21)/21,n)
    seeds=rng.multinomial(3,np.ones(3)/3,n)
    def array(family,key):
        x=d[d.family==family].pivot(index='seed',columns='drive',values=key)
        assert x.shape==(3,21) and not x.isna().any().any()
        return x.values
    results=[]
    for ref in ['F2','B2']:
        den=array('F1','small_L2_n')
        assert np.array_equal(den,array(ref,'small_L2_n'))
        diff=array('F1','small_L2_hits')-array(ref,'small_L2_hits')
        per_seed=diff.sum(1)/den.sum(1)
        sampled_den=((seeds@den)*drives).sum(1)
        sampled_num=((seeds@diff)*drives).sum(1)
        keep=sampled_den>0
        lo,hi=np.quantile(sampled_num[keep]/sampled_den[keep],[.025,.975])
        results.append(dict(comparison='F1-'+ref,seed_delta=per_seed.tolist(),sd=per_seed.std(ddof=1),
                            lo=lo,hi=hi,valid=int(keep.sum())))
    return results


def main():
    verify(ROOT,Path('outputs/d-source').read_text().strip())
    for file in FILES:
        assert (REPORT/file).read_bytes()==(BASE/'report'/file).read_bytes()
    protocol=yaml.safe_load(Path('configs/b2/train.yaml').read_text())['train']
    rows=[]
    frames=targets()
    for model in MODELS:
        folder=BASE/model
        info=dict(model=model)
        if model.startswith('f'):
            args=yaml.safe_load((folder/'args.yaml').read_text())
            assert int(args['seed'])==int(model.split('_')[1])
            for k,v in protocol.items():
                assert str(args[k])==str(v) or args[k]==v,(model,k,args[k],v)
            log=(ROOT/'logs'/('train_'+model+'.log')).read_text()
            best=int(re.findall(r'Best results observed at epoch (\d+)',log)[-1])
            table=pd.read_csv(folder/'results.csv')
            assert list(table.epoch)==list(range(1,best+21))
            info.update(best=best,epochs=len(table),seconds=float(table.time.iloc[-1]))
        else:
            old=Path('outputs/b2-backup/experiments/b2')/model/'full/weights/best.pt'
            assert hashlib.sha256(old.read_bytes()).hexdigest() in Path('configs/d/b2.sha256').read_text()
        p=pickle.loads((folder/'predictions_val.pkl').read_bytes())
        clean,counts=valid_for_kitti(p)
        info.update(counts)
        if counts['zero_area']:
            tmp=Path('outputs/d-clipped')/model
            tmp.mkdir(parents=True,exist_ok=True)
            (tmp/'predictions_val.pkl').write_bytes(pickle.dumps(clean))
            for name in ['kitti.json','speed.json']:
                (tmp/name).write_bytes((folder/name).read_bytes())
            a=evaluate(folder,frames)[0]
            b=evaluate(tmp,frames)[0]
            assert np.array_equal(a[['TP','FP','small_L2']],b[['TP','FP','small_L2']])
            info['delta_mAP_clean']=float(b.mAP50_95.iloc[0]-a.mAP50_95.iloc[0])
        rows.append(info)
    result=dict(models=rows,crossed=crossed(pd.read_csv(REPORT/'drives.csv')))
    Path('docs/d/audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
