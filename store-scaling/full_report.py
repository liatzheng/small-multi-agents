"""Rebuild solo-over-swarm plots from complete paired store-ledger trials."""
from collections import defaultdict
from pathlib import Path
import math
import sqlite3
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from report import match, mean_score, write_rows
from experiment import STORES, WIDTHS, KINDS, SOLOS, SYSTEMS, CAPS, GROUPS

LABELS={'solo12':'Gemma 3 12B','solo27':'Gemma 3 27B','solo26':'Gemma 4 26B A4B','solo31':'Gemma 4 31B'}
COLORS=['#007873','#86508A','#ae571c','#3463a2']
RATIO_COLUMNS='stores matched_accuracy solo solo_ref_accuracy_1536 workers solo_over_swarm_time solo_over_swarm_cost solo_median_seconds swarm_median_seconds solo_mean_usd swarm_mean_usd solo_low_cap solo_high_cap solo_high_fraction team_low_cap team_high_cap team_high_fraction'.split()


def render(db,groups,folder):
    data={s:{m:defaultdict(list) for m in SYSTEMS} for s in STORES}
    for stores,m,b,acc,cost,sec in db.execute('''SELECT c.stores,t.system,t.cap,t.accuracy,t.usd,t.seconds
              FROM trials t JOIN cases c USING(qid) WHERE c.gid<=?''',(groups,)):
        data[stores][m][b].append((acc,cost,sec))
    summary=[]
    for s,systems in data.items():
        for m,by_cap in systems.items():
            for b in CAPS:
                cell=by_cap[b]
                assert len(cell)==groups*len(KINDS)
                summary.append(dict(stores=s,system=m,output_cap=b,questions=len(cell),mean_accuracy=mean_score(cell)))
    write_rows(folder/'score-support.csv',summary,list(summary[0]))
    points=sorted(set(r['mean_accuracy'] for r in summary))
    candidates={.7,*points,*[(a+b)/2 for a,b in zip(points,points[1:])]}
    def supported(s,m,t):
        scores=[mean_score(cell) for cell in data[s][m].values()]
        return min(scores)-1e-12<=t<=max(scores)+1e-12
    def coverage(t):
        common_solos=sum(all(supported(s,m,t) for s in STORES) for m in SOLOS)
        common_widths=sum(all(supported(s,f'team{w}',t) for s in STORES) for w in WIDTHS)
        pairs=[sum(supported(s,m,t) for m in SOLOS)*sum(supported(s,f'team{w}',t) for w in WIDTHS)
               for s in STORES]
        return common_solos*common_widths,min(pairs),sum(pairs),-abs(.70-t)
    best=max(sorted(candidates),key=coverage)
    draw(folder,'matched-70',data,groups,.70)
    draw(folder,'matched-overlap',data,groups,best)


def draw(folder,prefix,data,groups,target):
    fig,axs=plt.subplots(1,2,sharex=True,sharey=True,figsize=(11,6.1))
    fig.subplots_adjust(left=.09,right=.975,top=.72,bottom=.25,wspace=.12)
    fig.text(.06,.92,'Solo Gemma models versus Gemma 3 4B swarms',fontsize=19,weight='bold')
    fig.text(.06,.855,f'{target:.1%} matched mean target accuracy · {groups*len(KINDS)} paired questions per panel')
    rows=[]
    handles=[]
    for ax,(stores,cells) in zip(axs,data.items()):
        fits={m:match(bs,target) for m,bs in cells.items()}
        ax.set_title(f'{stores} stores',loc='left',fontsize=14,weight='bold')
        for i,(m,label) in enumerate(LABELS.items()):
            solo=fits[m]
            xs,ys=[],[]
            for width in WIDTHS:
                team=fits[f'team{width}']
                if solo is None or team is None:
                    xs.append(math.nan); ys.append(math.nan)
                    continue
                x=solo['seconds']/team['seconds']; y=solo['cost']/team['cost']
                xs.append(x); ys.append(y)
                rows.append(dict(zip(RATIO_COLUMNS,[stores,target,label,mean_score(cells[m][1536]),width,x,y,
                    solo['seconds'],team['seconds'],solo['cost'],team['cost'],solo['low_cap'],solo['high_cap'],
                    solo['high_fraction'],team['low_cap'],team['high_cap'],team['high_fraction']])))
                ax.annotate(str(width),(x,y),xytext=(4,5 if i%2==0 else -11),textcoords='offset points',
                            size=8,color=COLORS[i])
            line,=ax.plot(xs,ys,'o-',color=COLORS[i],lw=1.8,ms=6,label=label)
            if ax is axs[0]:
                handles.append(line)
        if not any(r['stores']==stores for r in rows):
            ax.text(.5,.7,'No matched comparison at this score',ha='center',transform=ax.transAxes,fontsize=10)
        ax.axhline(1,ls='--',color='#799099',lw=1)
        ax.axvline(1,ls='--',color='#799099',lw=1)
        ax.grid(color='#e4e8e9',lw=.7)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Solo time / swarm time')
        ax.spines[['top','right']].set_visible(False)
    def limits(col):
        values=[1]+[r[col] for r in rows]
        low,high=min(values),max(values)
        pad=max((high/low)**.23,1.25)
        return low/pad,high*pad
    axs[0].set_xlim(limits('solo_over_swarm_time'))
    axs[0].set_ylim(limits('solo_over_swarm_cost'))
    for axis in (axs[0].xaxis,axs[0].yaxis):
        axis.set_major_locator(LogLocator(base=10,subs=[1,2,5]))
        axis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}×'))
        axis.set_minor_formatter(FuncFormatter(lambda v,pos:''))
    axs[0].set_ylabel('Solo cost / swarm cost')
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.79),ncol=4,frameon=False,fontsize=10)
    fig.text(.06,.105,'Numbers give the parallel worker count. Every swarm includes one additional 4B merger.',fontsize=10)
    fig.text(.06,.055,'Measured API charges and end-to-end times. Estimates mix adjacent output caps within the observed score range.',fontsize=9)
    tmp=folder/f'{prefix}.tmp.png'
    fig.savefig(tmp,dpi=165,facecolor='white')
    plt.close(fig)
    tmp.replace(folder/f'{prefix}.png')
    write_rows(folder/f'{prefix}.csv',rows,RATIO_COLUMNS)


if __name__=='__main__':
    directory=Path(sys.argv[1]).resolve()
    with sqlite3.connect((directory/'results.sqlite3').as_uri()+'?mode=ro',uri=True) as conn:
        counts=dict(conn.execute('SELECT c.gid,count(*) FROM trials t JOIN cases c USING(qid) GROUP BY c.gid'))
        n=0
        for g in range(1,GROUPS+1):
            if counts.get(g)!=len(STORES)*len(KINDS)*len(SYSTEMS)*len(CAPS):
                break
            n=g
        if n:
            render(conn,n,directory)
        else:
            print('Waiting for the first complete cohort.')
