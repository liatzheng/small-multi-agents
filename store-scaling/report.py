"""Cost and time of the solo model divided by the small-model swarm at matched accuracy."""
import csv
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent


def mean_score(cell):
    return st.mean(row[0] for row in cell)


def weighted_median(values):
    ordered = sorted(values)
    cumulative = 0
    for i,(value,weight) in enumerate(ordered):
        cumulative += weight
        if abs(cumulative - .5) < 1e-10 and i+1 < len(ordered):
            return (value+ordered[i+1][0])/2
        if cumulative >= .5:
            return value
    raise ValueError('Empty latency distribution')


def match(by_cap, target):
    """Mix adjacent output caps to attain the target in expectation on the observed cases."""
    settings = sorted(by_cap)
    for j,cap in enumerate(settings):
        cell = by_cap[cap]
        a = mean_score(cell)
        if abs(a-target)<1e-10:
            return dict(cost=st.mean(r[1] for r in cell),seconds=st.median(r[2] for r in cell),
                        low_cap=cap,high_cap=cap,high_fraction=0.)
        if j==0:
            continue
        low_cap=settings[j-1]
        low=by_cap[low_cap]
        b=mean_score(low)
        if min(a,b)<target<max(a,b):
            f=(target-b)/(a-b)
            times=[(r[2],(1-f)/len(low)) for r in low]+[(r[2],f/len(cell)) for r in cell]
            return dict(cost=(1-f)*st.mean(r[1] for r in low)+f*st.mean(r[1] for r in cell),
                        seconds=weighted_median(times),low_cap=low_cap,high_cap=cap,high_fraction=f)
    return None


def write_rows(path, rows, columns):
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w') as out:
        w=csv.DictWriter(out,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)


def save_plot(folder,prefix,cells,targets,solos,teams,subtitle,footer):
    # Preference is 50%. Choose a common score supported by the most team widths if necessary.
    # Break ties by closeness to 50%. All displayed lines use the same widths and target.
    scores={k:[mean_score(v) for v in vals.values()] for k,vals in cells.items()}
    def covers(name,target):
        return min(scores[name])-1e-12 <= target <= max(scores[name])+1e-12
    feasible=[t for t in targets if all(covers(k,t) for k in solos)]
    target=max(feasible,key=lambda t:(sum(covers(k,t) for k in teams),-abs(t-.50))) if feasible else None
    fits={k: match(by_cap,target) for k,by_cap in cells.items()} if target is not None else {}
    eligible=[k for k in teams if fits.get(k)]
    ratios=[]
    for solo,solo_label in solos.items():
        for team in eligible:
            s,g=fits[solo],fits[team]
            ratios.append(dict(solo=solo_label,swarm=teams[team],mean_accuracy=target,
                solo_over_swarm_time=s['seconds']/g['seconds'],solo_over_swarm_cost=s['cost']/g['cost'],
                solo_mean_usd=s['cost'],swarm_mean_usd=g['cost'],solo_median_s=s['seconds'],
                swarm_median_s=g['seconds'],solo_low=s['low_cap'],solo_high=s['high_cap'],
                solo_high_fraction=s['high_fraction'],swarm_low=g['low_cap'],swarm_high=g['high_cap'],
                swarm_high_fraction=g['high_fraction']))
    columns=('solo swarm mean_accuracy solo_over_swarm_time solo_over_swarm_cost solo_mean_usd '
             'swarm_mean_usd solo_median_s swarm_median_s solo_low solo_high solo_high_fraction '
             'swarm_low swarm_high swarm_high_fraction').split()
    write_rows(folder/f'{prefix}-ratios.csv',ratios,columns)
    support=[dict(system=k,token_cap=b,questions=len(v),mean_accuracy=mean_score(v),
                  mean_usd=st.mean(r[1] for r in v),median_seconds=st.median(r[2] for r in v))
             for k,bs in cells.items() for b,v in sorted(bs.items())]
    write_rows(folder/f'{prefix}-scores.csv',support,list(support[0]))
    fig,ax=plt.subplots(figsize=(9,5.15),layout='constrained')
    ink='#203448'
    fig.suptitle('Solo agents versus store-ledger swarms',fontsize=19,fontweight='bold',color=ink)
    if ratios:
        ax.set_title(f'{subtitle}  ·  {target:.1%} matched mean accuracy',fontsize=11,color=ink,pad=14)
        for i,name in enumerate(solos.values()):
            points=[r for r in ratios if r['solo']==name]
            xs=[r['solo_over_swarm_time'] for r in points]
            ys=[r['solo_over_swarm_cost'] for r in points]
            color=['#006e71','#835292'][i]
            ax.plot(xs,ys,'o-',color=color,linewidth=2,ms=8,label=name)
            for j,(r,x,y) in enumerate(zip(points,xs,ys)):
                ax.annotate(r['swarm'],(x,y),xytext=(6,7 if i==0 else -13),textcoords='offset points',
                            color=color,fontsize=9,weight='bold')
        ax.axhline(1,ls='--',color='#758995',lw=1)
        ax.axvline(1,ls='--',color='#758995',lw=1)
        for axis,vals in [(ax.xaxis,[r['solo_over_swarm_time'] for r in ratios]),
                          (ax.yaxis,[r['solo_over_swarm_cost'] for r in ratios])]:
            lo,hi=min([1]+vals),max([1]+vals)
            pad=max(.15*(hi-lo),.1)
            axis.set_view_interval(max(0,lo-pad),hi+pad*1.9,ignore=True)
            axis.set_major_locator(MaxNLocator(nbins=6))
            axis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}×'))
        ax.set_xlabel('Solo time / swarm time',color=ink)
        ax.set_ylabel('Solo cost / swarm cost',color=ink)
        ax.legend(loc='best',frameon=False)
    else:
        ax.set_title(subtitle+'  ·  Measured score ranges',fontsize=11)
        for j,(k,label) in enumerate({**solos,**teams}.items()):
            ax.plot([min(scores[k]),max(scores[k])],[j,j],'o-',color='#006e71')
        ax.set_yticks(range(len(cells)),list(solos.values())+list(teams.values()))
        ax.set_xlabel('Observed mean accuracy')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.0%}'))
        footer='No common score supports a ratio for both solo models and any team width.\n'+footer
    ax.spines[['top','right']].set_visible(False)
    ax.grid(color='#dfe6e8',lw=.7)
    ax.set_axisbelow(True)
    fig.supxlabel(footer,fontsize=9,color='#465d6b')
    tmp=folder/f'{prefix}.tmp.png'
    fig.savefig(tmp,dpi=170,facecolor='white')
    plt.close(fig)
    os.replace(tmp,folder/f'{prefix}.png')


def render_new(db, groups):
    from run import SYSTEMS, CAPS, KINDS
    cells={s:defaultdict(list) for s in SYSTEMS}
    for s,cap,accuracy,cost,seconds in db.execute(
            'SELECT system,cap,accuracy,usd,seconds FROM runs WHERE gid<=?',(groups,)):
        cells[s][cap].append((accuracy,cost,seconds))
    assert all(len(cells[s][b])==groups*len(KINDS) for s in SYSTEMS for b in CAPS)
    # Include all cell endpoints and midpoints to handle narrow or disjoint score overlap.
    ends=sorted({mean_score(v) for bs in cells.values() for v in bs.values()})
    targets=sorted(set([.5]+ends+[(a+b)/2 for a,b in zip(ends,ends[1:])]))
    save_plot(HERE,'overnight',cells,targets,{'solo12':'Gemma 12B solo','solo27':'Gemma 27B solo'},
              {f'team{n}':f'{n} workers' for n in (2,4,8)},
              f'{groups*len(KINDS)} paired questions · eight stores each',
              'Each team uses Gemma 4B workers and a 4B merger. The same questions enter every setting.\n'
              'Actual billed cost and end-to-end time. The matched score mixes adjacent token caps.')


def render_archive():
    root=Path.home()/'small-multi-agents/results/ledger_prose'
    cells={}
    common=None
    for key,size,stem in [('solo',27,'single_agent_trace'),('peers',12,'peers_tree_trace')]:
        path=root/f'gemma-3-{size}b-it'/'b32000'/f'{stem}.jsonl'
        with path.open() as source:
            rows=[r for r in map(json.loads,source) if r['width']==8 and r['question_type']=='top_customer']
        rows.sort(key=lambda r:r['group_id'])
        keys=[(r['group_id'],r['prompt'],tuple(r['answer'])) for r in rows]
        if common is None:
            common=keys
        assert keys==common and len(keys)==30 and sum(r['correct'] for r in rows)==21
        pin,pout=(.08,.16) if size==27 else (.05,.15)
        cells[key]={32000:[(r['target_accuracy'],(pin*r['input_tokens']+pout*r['output_tokens'])/1e6,
                            r['critical_seconds']) for r in rows]}
    save_plot(HERE,'archived-eight-stores',cells,[.70],{'solo':'Gemma 27B solo'},
              {'peers':'12B team'},'30 top-customer questions · eight stores each',
              'Both systems answered 21 of 30 questions correctly at a 32k total-token cap.\n'
              'The 12B team used peer planning and a merge tree. Cost is estimated. Time is the logged critical path.')


if __name__=='__main__':
    render_archive()
