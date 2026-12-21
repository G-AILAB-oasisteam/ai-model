"""Plot prespecified and secondary uncertainty summaries from D aggregates."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    folder=Path('docs/d')
    d=pd.read_csv(folder/'results/metrics.csv').query("mode=='budget'")
    paired=pd.read_csv(folder/'results/paired.csv').query("mode=='budget' and metric=='small_L2'")
    crossed=json.loads((folder/'audit.json').read_text())['crossed']
    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    colors=['#007369','#CE510F','#344E7B']
    names=['B2','F1','F2']
    for (seed,g),col in zip(d.groupby('seed'),colors):
        left.plot(names,100*g.set_index('family').loc[names,'small_L2'],marker='o',lw=1.6,c=col,label=str(seed))
    left.set(ylabel='Small L2 Recall (%)',title='A    Validation by training seed',ylim=(35,55))
    left.legend(ncol=3,loc='upper center',frameon=False,fontsize=9)
    left.grid(axis='y',alpha=.25)
    right.axvline(0,color='.5',lw=.8)
    right.axvline(2,color='#007369',lw=1,ls='--',label='+2 pp criterion')
    for j,row in enumerate(crossed):
        key=row['comparison']
        ref=paired[paired.comparison==key].iloc[0]
        for k,bounds in enumerate([ref,row]):
            y=3-2*j-k
            right.plot([100*bounds['lo'],100*bounds['hi']],[y,y],color=colors[k],lw=2)
            right.scatter(100*ref.estimate,y,color=colors[k],s=28)
    right.set(yticks=[3,2,1,0],yticklabels=['F1−F2   Drives','F1−F2   Drives + seeds',
              'F1−B2   Drives','F1−B2   Drives + seeds'],xlabel='Recall difference (percentage points)',
              ylim=(-1,3.5),title='B    Paired 95% intervals')
    right.legend(loc='lower right',frameon=False,fontsize=8)
    for ax in [left,right]:
        ax.spines[['top','right']].set_visible(False)
    for ext in ['pdf','png']:
        fig.savefig(folder/('seeds.'+ext),dpi=300)


if __name__=='__main__':
    main()
