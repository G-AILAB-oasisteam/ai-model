"""B2 reference inference and pre-specified diagnostic gate."""
import sys
import pandas as pd
from scripts.g_worker import BASE,WORK,ROOT,weights,read,dump

if __name__=='__main__':
    if sys.argv[1]=='diagnose':
        m=pd.read_csv(BASE/'base42/metrics.csv').query("mode=='fixed' and group=='A'").iloc[0]
        print(m.filter(regex='^overlap_|^single$|^pairs$'))
        assert m.single>0
    else:
        seed,size=map(int,sys.argv[1:])
        name=f'b{seed}_{size}'
        config=read(ROOT/'configs/baseline_finetuned.yaml')
        config['experiment']=dict(name=name,out_dir='experiments/g/'+name)
        config['model'].update(weights=str(weights(seed)),imgsz=size)
        dump(WORK/(name+'.yaml'),config)
