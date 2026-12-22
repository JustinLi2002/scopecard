"""Main paper figure. Read both panels directly from the underlying records."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent/'results'


def read(file):
    with (OUT/file).open(encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def main():
    data=[r for r in read('coco_joint.tsv') if r['family']=='primary6']
    checks=[r for r in read('margin_pairs.tsv') if r['seed']=='mean']
    ink,teal,orange,grid='#192e43','#00685e','#ad4a03','#e0e5eb'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.35,'pdf.fonttype':42,
                         'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink})
    fig=plt.figure(figsize=(6.75,1.97))
    left=fig.add_axes([.191,.224,.241,.610])
    labels={'clip':'CLIP','openclip':'OpenCLIP','siglip2':'SigLIP 2','qwen':'Qwen'}
    for j,r in enumerate(data):
        if not j%2:
            left.axhspan(j-.5,j+.5,color='#f2f5f7',lw=0)
        lo,v,hi=(100*float(r[k]) for k in ('low','estimate','high'))
        color=teal if int(r['resolved']) else ink
        left.hlines(j,lo,hi,lw=1.4,color=color)
        left.vlines([lo,hi],j-.12,j+.12,lw=.85,color=color)
        left.scatter(v,j,s=12,color=color,zorder=3)
    left.axvline(0,ls='--',lw=.65,color=ink)
    left.set_yticks(range(6),[' − '.join(labels[k] for k in r['pair'].split('-')) for r in data],fontsize=7.0)
    left.set_ylim(5.5,-.5)
    left.set_xlim(-2.12,2.78)
    left.set_xticks([-2,-1,0,1,2])
    left.set_xlabel('1K minus 5K (pp)',labelpad=2.2)
    fig.text(.011,.904,'a   COCO     Change in Recall@1 gap',fontsize=8.2,weight='bold')
    for k,(name,n) in enumerate([('wn',10),('coco',6)]):
        ax=fig.add_axes([.491+k*.266,.224,.214,.493])
        title=('b   WN18RR' if k==0 else 'c   COCO')
        ax.set_title(title,loc='center',fontsize=8.2,pad=4.2,fontweight='bold',color=ink)
        relevant=[v for v in checks if v['dataset']==name]
        x=sorted(set(int(v['bands']) for v in relevant))
        assert x==[1,3,4,5,8,11,16]
        ax.axvspan(2.62,3.38,color='#ebeef1',lw=0,zorder=-2)
        for key,color,style,marker in [('preserved',teal,'-','o'),('direction',orange,'--','s')]:
            y=[]
            for level in x:
                block=[r for r in relevant if int(r['bands'])==level]
                assert len(block)==n
                y.append(sum(int(r[key]) for r in block))
            ax.plot(range(len(x)),y,ls=style,color=color,marker=marker,ms=4.8 if marker=='o' else 3.1,
                    markerfacecolor='white' if marker=='o' else orange,markeredgewidth=1 if marker=='o' else .55,
                    lw=1.25 if marker=='o' else 1.1,zorder=4)
        ax.set_xticks(range(7),x)
        ax.set_xlim(-.35,6.35)
        ax.set_ylim(-.06*n,1.06*n)
        ax.set_yticks([0,2,4,6,8,10] if n==10 else [0,2,4,6])
        ax.grid(axis='y',color=grid,lw=.65)
        ax.set_xlabel('Rank bands',labelpad=2.2)
        ax.get_xticklabels()[3].set_fontweight('bold')
    fig.legend(handles=[Line2D([],[],lw=1.4,marker='o',markersize=4,markerfacecolor='white',color=teal,label='MRR winner'),
                       Line2D([],[],lw=1.2,ls='--',marker='s',markersize=3,color=orange,label='Winner and gap change')],
               loc='upper center',bbox_to_anchor=(.728,1.006),frameon=False,ncol=2,fontsize=7.1,
               handletextpad=.5,columnspacing=1.4,handlelength=1.4)
    for ax in fig.axes:
        ax.tick_params(length=0,pad=2.7)
        for edge in ax.spines.values():
            edge.set_visible(False)
    fig.savefig(OUT/'margin_paper.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

if __name__=='__main__':
    main()
