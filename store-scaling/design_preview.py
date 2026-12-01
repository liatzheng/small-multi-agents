"""Draw the requested design with invented inputs. This script never calls a model."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

workers = [2, 4, 8, 16]
# Hypothetical seconds and USD per 1,000 questions at a shared 70% target.
panels = {
    8: dict(swarm_time=[24, 18, 12, 10], swarm_cost=[1.0, 1.4, 1.9, 2.7],
            solo={'Gemma 12B': (29, 1.40), 'Gemma 27B': (9, .82)}),
    16: dict(swarm_time=[50, 32, 21, 15], swarm_cost=[2.0, 2.6, 3.6, 5.0],
             solo={'Gemma 12B': (69, 2.90), 'Gemma 27B': (24, 1.65)}),
}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#193444',
                     'axes.labelcolor':'#193444','xtick.color':'#494f56','ytick.color':'#494f56'})
fig,axs=plt.subplots(1,2,figsize=(11.2,5.85),sharex=True,sharey=True)
fig.subplots_adjust(left=.085,right=.968,bottom=.245,top=.72,wspace=.12)
fig.text(.057,.932,'How does solo capability change the cost–time tradeoff?',fontsize=20,weight='bold')
fig.text(.057,.871,'Design preview with invented values   ·   70% mean target accuracy for every point',fontsize=12,color='#405864')
palette={'Gemma 12B':'#007873','Gemma 27B':'#86508A'}
for ax,(stores,d) in zip(axs,panels.items()):
    ax.set(xscale='log',yscale='log',xlim=(.30,6.1),ylim=(.23,2.2))
    ax.set_title(f'{stores} stores',fontsize=14,weight='bold',loc='left',pad=10)
    for axis,ticks in [(ax.xaxis,[.4,.6,1,2,3,5]),(ax.yaxis,[.25,.4,.6,1,1.5,2])]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([f'{v:g}×' for v in ticks]))
        axis.set_minor_locator(NullLocator())
    ax.fill_between([.30,1],.23,1,facecolor='#eef1f7',zorder=0)
    ax.grid(color='#dce3e6',lw=.65)
    ax.set_axisbelow(True)
    ax.axvline(1,color='#7a8991',lw=1,ls=(0,(4,4)))
    ax.axhline(1,color='#7a8991',lw=1,ls=(0,(4,4)))
    for j,(name,(t,c)) in enumerate(d['solo'].items()):
        xs=[t/v for v in d['swarm_time']]
        ys=[c/v for v in d['swarm_cost']]
        ax.plot(xs,ys,'o-',lw=2.1,ms=7,color=palette[name],markeredgecolor='white',label=f'{name} solo')
        for w,x,y in zip(workers,xs,ys):
            ax.annotate(str(w),(x,y),xytext=(3,7),textcoords='offset points',weight='bold',fontsize=9,color=palette[name])
    ax.text(.32,.247,'Solo faster and cheaper',color='#546576',fontsize=9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4)
    ax.set_xlabel('Solo time / swarm time',labelpad=7)
axs[0].set_ylabel('Solo cost / swarm cost',labelpad=7)
fig.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.51,.799),ncol=2,frameon=False)
fig.text(.057,.103,'Point labels give the number of parallel 4B workers. One additional 4B agent merges their reports.',fontsize=10)
fig.text(.057,.055,'Both lines in each panel use identical swarm values. Each question has eight transaction rows per store.',fontsize=10,color='#405864')
fig.savefig(Path(__file__).with_name('design-preview.png'),dpi=170,facecolor='white')
