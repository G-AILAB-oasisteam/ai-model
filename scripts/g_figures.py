"""Figures for paired outcomes and the training graph."""
from scripts.g_report import OUT,plt,pd,np


def main():
    t=pd.read_csv(OUT/'transitions.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,mode,label in zip(axes,['fixed','equal'],['Transferred threshold','899 false positives']):
        tab=t[t['mode']==mode].groupby(['prev','curr']).n.sum().unstack().values
        ax.imshow(tab,cmap='Blues',vmin=0,vmax=760)
        for i,j in np.ndindex(tab.shape):
            ax.text(j,i,str(tab[i,j]),ha='center',va='center',color='white' if tab[i,j]>400 else '#152944',fontsize=14)
        ax.set(xticks=range(3),yticks=range(3),xlabel='Detected with pair loss',ylabel='Detected at baseline',title=label)
    fig.suptitle('Cars detected per pair  /  564 pairs × 3 seeds')
    fig.savefig(OUT/'transitions.pdf')
    fig.savefig(OUT/'transitions.png',dpi=200)
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    ax.set_xlim(0,11)
    ax.set_ylim(0,4)
    ax.axis('off')
    def block(x,y,title,train=False):
        ax.text(x,y,title,ha='center',va='center',color='white',fontsize=10,
                bbox=dict(boxstyle='round,pad=.68',fc='#975022' if train else '#155766',ec='none'))
    def line(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.6,color='#445465'))
    for x,label in zip([1,3.2,5.6,8,10],['800 × 800','Backbone\n0–10','PAN / FPN\nP3, P4, P5','Detect 23\n13,125 sites','NMS']):
        block(x,3,label)
    for x,y in [(1.65,2.48),(3.96,4.76),(6.45,7.15),(8.9,9.57)]:
        line((x,3),(y,3))
    block(1.4,1,'GT pairs\nIoU ≥ 0.30',True)
    block(4,1,'TAL positives\nnearest GT by IoU',True)
    block(7,1,'Decoded DFL\ndirected error',True)
    block(9.75,1,'Detection loss\n+ 0.5 × penalty',True)
    for x,y in [(2.16,2.95),(5.1,6.08),(7.93,8.84)]:
        line((x,1),(y,1))
    line((8,2.54),(7,1.48))
    line((7.64,2.56),(4.3,1.5))
    ax.text(.35,3.72,'INFERENCE',weight='bold',color='#155766')
    ax.text(.35,1.85,'TRAINING ONLY',weight='bold',color='#975022')
    fig.savefig(OUT/'architecture.pdf')
    fig.savefig(OUT/'architecture.png',dpi=180)


if __name__=='__main__':
    main()
