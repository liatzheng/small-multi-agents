"""Fit matched-score cost and time on Paradigm 3's Git-to-Zig runs.

Run: python3 fit.py /path/to/raising-the-roof/data
Inputs from https://github.com/paradigm-3-institute/raising-the-roof/tree/main/data
Requires numpy and matplotlib. Writes results alongside this script.

Terra: original self-organized teams at 2M, 8M and 32M planned token budgets.
Match mean terminal score by piecewise-linear interpolation of log cost, log
median active hours and log mean tokens. A linear-scale sensitivity check and
within-configuration run bootstrap are in matched-scores.csv. Bootstrap draws
that do not bracket a target are omitted from that target's interval.
Sol: for the ordinary single agent with an 8M budget, interpolate each timed
score trajectory on a common weighted-token axis; invert the mean score curve.
Prorate each run's API cost by its weighted-token fraction. Prices are the
authors' November 23, 2026 rates. The time measure excludes usage-limit waits,
pauses, and host downtime. The fit estimates configuration means for quality
and cost, and medians for time; it is not an individual-run deadline guarantee.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
TARGETS = np.array([15., 20., 25.])
BUDGETS = (2, 8, 32)
WIDTHS = (2, 4, 8)
# Columns of a row from one run, or of the summary of a configuration.
SCORE, TOKENS, COST, HOURS, ELAPSED = range(5)


def read_csv(folder, name):
    with (folder / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, records):
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def run_costs(folder):
    """Apply the authors' context-tier rates and their no-log imputation."""
    prices = {(p['model_id'], p['tier']): np.array([float(p[k]) for k in
              ('input', 'cached_input', 'cache_write', 'output')])
              for p in read_csv(folder, 'prices')}
    groups = defaultdict(list)
    for row in read_csv(folder, 'tokens'):
        groups[row['run']].append(row)
    totals, missing = {}, {}
    family_sums, model_sums = defaultdict(lambda: np.zeros(2)), defaultdict(lambda: np.zeros(2))
    for run, rows in groups.items():
        models = {r['model_id'] for r in rows}
        if len(models) != 1:
            continue
        model = rows[0]['model_id']
        base = prices[model, 'base']
        spend, flat_spend = 0., 0.
        for row in rows:
            i, c, w, o = (int(row[k]) for k in
                          ('input_tokens', 'cached_input_tokens', 'cache_write_tokens', 'output_tokens'))
            counts = np.array([i - c - w, c, w, o]) / 1e6
            spend += counts @ prices.get((model, row['tier']), base)
            flat_spend += counts @ base
        family = re.sub(r'-(r|p)\d+.*$', '', run)
        if model.startswith('gpt') and any(row['tier'] == 'no log' for row in rows):
            missing[run] = family, model, flat_spend
        else:
            totals[run] = spend
            family_sums[family] += (spend, flat_spend)
            model_sums[model] += (spend, flat_spend)
    for run, (family, model, flat) in missing.items():
        actual, base = family_sums.get(family, model_sums[model])
        totals[run] = flat * actual / base
    return totals


def summarize(rows):
    # Mean score and spend, median duration across runs, as labeled in outputs.
    return np.array([rows[:, SCORE].mean(), rows[:, TOKENS].mean(), rows[:, COST].mean(),
                     np.median(rows[:, HOURS]), np.median(rows[:, ELAPSED])])


def budget_fit(scores, outcomes, targets, log_outcome=True):
    """Interpolate within adjacent budget cells, never extrapolate across scores."""
    result = np.full((len(targets), outcomes.shape[1]), np.nan)
    for i, target in enumerate(targets):
        for j in range(len(scores)-1):
            if scores[j] <= target <= scores[j+1] and scores[j] < scores[j+1]:
                w = (target-scores[j]) / (scores[j+1]-scores[j])
                lo, hi = outcomes[j], outcomes[j+1]
                result[i] = (np.exp((1-w)*np.log(lo) + w*np.log(hi)) if log_outcome
                             else (1-w)*lo + w*hi)
                break
    return result


def load_data(folder):
    costs = run_costs(folder)
    runs = read_csv(folder, 'runs')
    groups = defaultdict(list)
    sol_ids = []
    for r in runs:
        if (r['task'] != 'gitzig' or r['counted'] != '1' or r['series'] or r['variant']
            or (r['model'],r['setup']) not in {('sol','solo'),('terra','board')}):
            continue
        width, budget = int(r['team_size']), int(float(r['budget_M']))
        record = [float(r['final']), float(r['weighted_tokens_M']), costs[r['run']],
                  float(r['active_hours']), float(r['elapsed_hours'])]
        groups[width,budget].append(record)
        if width == 1 and budget == 8:
            sol_ids.append((r['run'],record))
    events = defaultdict(list)
    for e in read_csv(folder, 'score_events'):
        events[e['run']].append([float(e['weighted_tokens'])/1e6, float(e['score']),
                                 float(e['active_hours'])])
    # Use only the shared interior of all timed Sol trajectories.
    traces = []
    for run, end in sol_ids:
        e = np.array(events[run])
        tokens = np.unique(e[:,0])
        scores = [max(e[e[:,0]==k,1]) for k in tokens]
        times = [max(e[e[:,0]==k,2]) for k in tokens]
        traces.append((tokens, np.maximum.accumulate(scores), times, end[COST]/end[TOKENS]))
    return {k:np.array(v) for k,v in groups.items()}, traces


def sol_inputs(traces):
    low, high = max(t[0][0] for t in traces), min(t[0][-1] for t in traces)
    knots = np.unique(np.concatenate(([low, high], *[t[0] for t in traces])))
    knots = knots[(knots >= low) & (knots <= high)]
    scores = np.array([np.interp(knots,t[0],t[1]) for t in traces])
    times = np.array([np.interp(knots,t[0],t[2]) for t in traces])
    rates = np.array([t[3] for t in traces])
    return knots, scores, times, rates


def sol_fit(inputs, indices, targets):
    knots, scores, times, rates = inputs
    mean_score = scores[indices].mean(axis=0)
    assert min(targets) >= mean_score[0] and max(targets) <= mean_score[-1]
    tokens = np.interp(targets, mean_score, knots)
    hours = np.median([np.interp(tokens,knots,t) for t in times[indices]],axis=0)
    return np.column_stack([tokens,tokens*rates[indices].mean(),hours])


def check_first_recorded_scores(folder):
    """Independent check with observed milestones in fixed-budget runs.

    For Terra only, checkpoint time assumes a constant rate of weighted tokens
    over the run's active hours. Checkpoint dollars for both models use the
    run's full-run price per weighted token. Keep missing/failed counts visible.
    """
    runs = read_csv(folder, 'runs')
    costs = run_costs(folder)
    snapshots, events = defaultdict(list), defaultdict(list)
    for row in read_csv(folder, 'snapshots'):
        snapshots[row['run']].append((float(row['weighted_tokens']) / 1e6,
                                      float(row['score'])))
    for row in read_csv(folder, 'score_events'):
        events[row['run']].append((float(row['weighted_tokens']) / 1e6,
                                   float(row['score']), float(row['active_hours'])))
    result = []
    for n in (1, *WIDTHS):
        model, setup, budget = ('sol', 'solo', 8) if n == 1 else ('terra', 'board', 32)
        group = [r for r in runs if r['task'] == 'gitzig' and r['counted'] == '1'
                 and not r['series'] and not r['variant'] and r['model'] == model
                 and r['setup'] == setup and int(r['team_size']) == n
                 and float(r['budget_M']) == budget]
        source = events if n == 1 else snapshots
        available = [r for r in group if source[r['run']]]
        for q in TARGETS:
            hits = []
            for r in available:
                hit = next((v for v in sorted(source[r['run']]) if v[1] >= q), None)
                if hit is None:
                    continue
                fraction = hit[0] / float(r['weighted_tokens_M'])
                time = hit[2] if n == 1 else fraction * float(r['active_hours'])
                hits.append((hit[0], fraction * costs[r['run']], time))
            tokens, usd, hours = np.median(hits, axis=0)
            result.append(dict(score_pct=q, model=model, agents=n, budget_M=budget,
                               all_runs=len(group), runs_with_checkpoints=len(available),
                               runs_with_logged_hit=len(hits), median_M_at_first_logged_hit=tokens,
                               median_prorated_usd=usd, median_hours=hours,
                               time_source='logged' if n == 1 else 'prorated full-run active time'))
    write_csv('checkpoint-check.csv', result)


def fit(folder):
    groups, traces = load_data(folder)
    endpoints = []
    for (n,b), rows in sorted(groups.items()):
        q,wt,c,t,h = summarize(rows)
        endpoints.append(dict(agents=n, model='Sol' if n==1 else 'Terra', budget_M=b, runs=len(rows),
                              mean_score_pct=q,mean_weighted_tokens_M=wt,mean_usd=c,
                              median_active_h=t,median_elapsed_h=h))
    write_csv('measured-endpoints.csv',endpoints)
    inputs=sol_inputs(traces)
    sol=sol_fit(inputs,np.arange(len(traces)),TARGETS)
    fitted={1:sol}
    linear={1:sol}
    for n in WIDTHS:
        cells=np.array([summarize(groups[n,b]) for b in BUDGETS])
        fitted[n]=budget_fit(cells[:,SCORE],cells[:,1:4],TARGETS)
        linear[n]=budget_fit(cells[:,SCORE],cells[:,1:4],TARGETS,False)
    rng=np.random.default_rng(2823)
    draws=3000
    boot=np.full((draws,4,len(TARGETS),3),np.nan)
    for draw in range(draws):
        boot[draw,0]=sol_fit(inputs,rng.integers(len(traces),size=len(traces)),TARGETS)
        for i,n in enumerate(WIDTHS,1):
            cells=[]
            for b in BUDGETS:
                vs=groups[n,b]
                cells.append(summarize(vs[rng.integers(len(vs),size=len(vs))]))
            cells=np.array(cells)
            boot[draw,i]=budget_fit(cells[:,SCORE],cells[:,1:4],TARGETS)
    matched=[]
    for i,n in enumerate((1,*WIDTHS)):
        for j,target in enumerate(TARGETS):
            b,c,t=fitted[n][j]
            speed=sol[j,2]/t
            cost_ratio=c/sol[j,1]
            d=boot[:,i,j]
            valid=np.isfinite(d[:,0])
            reference=boot[valid,0,j]
            samples=d[valid]
            lo,hi=np.quantile(samples,[.025,.975],axis=0)
            sl,sh=np.quantile(reference[:,2]/samples[:,2],[.025,.975])
            cl,ch=np.quantile(samples[:,1]/reference[:,1],[.025,.975])
            bl,bh=np.quantile(samples[:,0]/reference[:,0],[.025,.975])
            matched.append(dict(score_pct=target,model='Sol' if n==1 else 'Terra',agents=n,
                weighted_tokens_M=b,tokens_lo=lo[0],tokens_hi=hi[0],usd=c,usd_lo=lo[1],usd_hi=hi[1],
                active_hours=t,hours_lo=lo[2],hours_hi=hi[2],speedup_vs_sol=speed,speedup_lo=sl,speedup_hi=sh,
                cost_multiple_vs_sol=cost_ratio,cost_multiple_lo=cl,cost_multiple_hi=ch,
                weighted_token_multiple_vs_sol=b/sol[j,0],token_multiple_lo=bl,token_multiple_hi=bh,
                linear_scale_usd=linear[n][j,1],linear_scale_hours=linear[n][j,2],
                bootstrap_draws_supported=int(valid.sum()),bootstrap_draws=draws))
    write_csv('matched-scores.csv',matched)
    check_first_recorded_scores(folder)
    draw_chart(matched)
    return endpoints,matched


def draw_chart(matched):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ink,teal='#182f40','#007b74'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':ink,
                         'text.color':ink,'xtick.color':'#48606b','ytick.color':'#48606b'})
    fig,axs=plt.subplots(1,3,figsize=(11,4.95),sharex=True,sharey=True)
    fig.subplots_adjust(top=.76,bottom=.29,left=.079,right=.973,wspace=.14)
    fig.text(.032,.926,'What does faster progress on Git-to-Zig cost?',size=20,weight='bold')
    fig.text(.032,.855,'Matched mean test-pass rates for GPT-6.1 Sol and self-organized GPT-6.1 Terra teams',size=11)
    for ax,q in zip(axs,TARGETS):
        pts=[r for r in matched if r['score_pct']==q]
        ax.set(xscale='log',yscale='log',xlim=(.29,7.9),ylim=(1.8,170))
        ax.set_title(f'{q:.0f}% of tests',loc='left',size=13,weight='bold',pad=10)
        ax.grid(axis='both',color='#e5e9ea',linewidth=.8);ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(FixedLocator([.5,1,2,4]))
        ax.xaxis.set_major_formatter(FixedFormatter(['0.5','1','2','4']))
        ax.yaxis.set_major_locator(FixedLocator([2,5,10,20,50,100]))
        ax.yaxis.set_major_formatter(FixedFormatter(['$2','$5','$10','$20','$50','$100']))
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=4)
        # Lowest estimated cost allowed by each deadline (four fitted choices).
        ordered=sorted(pts,key=lambda r:r['active_hours'])
        xx=[r['active_hours'] for r in ordered];yy=np.minimum.accumulate([r['usd'] for r in ordered])
        ax.step(xx+[7.9],list(yy)+[yy[-1]],where='post',color='#93a7a9',lw=1.5,zorder=1)
        for r in pts:
            n=r['agents'];x=r['active_hours'];y=r['usd']
            ax.hlines(y, r['hours_lo'], r['hours_hi'], color='#87a0aa', lw=1.1, zorder=2)
            ax.vlines(x, r['usd_lo'], r['usd_hi'], color='#87a0aa', lw=1.1, zorder=2)
            ax.scatter(x,y,c=ink if n==1 else teal,marker='D' if n==1 else 'o',
                       s=49,edgecolor='white',linewidth=.8,zorder=3)
            dy=7 if n in (1,4) else -13
            ax.annotate('Sol' if n==1 else str(n),(x,y),xytext=(3,dy),textcoords='offset points',
                        weight='bold',color=ink if n==1 else teal,fontsize=9)
    axs[0].set_ylabel('Estimated API cost per run',labelpad=6)
    fig.text(.53,.195,'Median active wall-clock hours',ha='center',size=11)
    fig.legend(handles=[Line2D([],[],color=teal,ls='',marker='o',label='Terra team size'),
                        Line2D([],[],color=ink,ls='',marker='D',label='One Sol agent'),
                        Line2D([],[],color='#93a7a9',label='Cheapest fitted choice by deadline')],
               ncol=3,loc='center',bbox_to_anchor=(.51,.125),frameon=False)
    note = ('Whiskers show 95% run-bootstrap intervals among samples that bracket the target. '
            'Terra uses budget endpoints. Sol uses timed checkpoints.')
    fig.text(.032,.04,note,size=9,color='#50646e')
    fig.savefig(OUTPUT/'cost-speed.png',dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,help='public raising-the-roof/data directory')
    args=parser.parse_args()
    fit(args.data)
