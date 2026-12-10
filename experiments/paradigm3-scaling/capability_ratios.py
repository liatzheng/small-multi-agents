"""Solo-over-swarm cost and time ratios at a common mean Git-to-Zig score.

Run: python3 capability_ratios.py /path/to/raising-the-roof/data
Source: https://github.com/paradigm-3-institute/raising-the-roof/tree/main/data

Columns follow fit.py: score, spent weighted tokens (millions), API cost
(USD), active hours and elapsed hours. Use mean score and cost and median
active hours. Match the target by interpolating log cost and log time between
adjacent budget endpoints only. The bootstrap resamples whole runs within
each setting. Each resampled swarm is shared by both stronger solo comparisons.
Intervals are conditional on the resampled scores bracketing the target.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
import numpy as np

from fit import COST, HOURS, OUTPUT, SCORE, budget_fit, read_csv, run_costs, summarize, write_csv

TARGET = 25.
WIDTHS = (2, 4, 8)
SOLOS = {
    'sonnet': ('Claude Sonnet 5.5', '#A64714'),
    'sol': ('GPT-6.1 Sol', '#554A9A'),
}
MODEL_NAMES = {'terra': 'GPT-6.1 Terra', **{k: label for k, (label, _) in SOLOS.items()}}


def select_runs(folder):
    groups = defaultdict(lambda: defaultdict(list))
    prices = run_costs(folder)
    solo_at_8m = defaultdict(list)
    swarm_scores = defaultdict(list)
    for r in read_csv(folder, 'runs'):
        if r['task'] != 'gitzig' or r['counted'] != '1':
            continue
        model, setup = r['model'], r['setup']
        budget = float(r['budget_M'])
        if (setup == 'solo' and budget == 8 and model in MODEL_NAMES and r['part'] == 'main'
                and not r['variant'] and not r['series']):
            solo_at_8m[model].append(float(r['final']))
        if model == 'terra' and setup == 'board' and not r['variant']:
            width = int(r['team_size'])
            swarm_scores[width, budget, r['series']].append(float(r['final']))
            if width not in WIDTHS or r['series'] or r['part'] != 'main':
                continue
            key = width
        elif (model == 'sol' and setup == 'notalk' and r['variant'] == 'plain prompt'
              and not r['series']):
            # Each no-talk control row is one independent model, without teammates.
            key = model
            budget = float(r['per_agent_M'])
        elif (model == 'sonnet' and setup == 'solo' and r['part'] == 'main'
              and not r['variant'] and not r['series']):
            key = model
        else:
            continue
        groups[key][budget].append([float(r['final']), float(r['weighted_tokens_M']),
                                    prices[r['run']], float(r['active_hours']), float(r['elapsed_hours'])])
    arrays = {k: [np.asarray(by_budget[b]) for b in sorted(by_budget)] for k, by_budget in groups.items()}
    return arrays, solo_at_8m, swarm_scores


def estimate(groups):
    cells = np.array([summarize(runs) for runs in groups])
    return budget_fit(cells[:, SCORE], cells[:, [COST, HOURS]], [TARGET])[0]


def build_ratios(groups, solo_scores):
    rng = np.random.default_rng(2823)
    estimates = {key: estimate(rows) for key, rows in groups.items()}
    samples = {}
    for key, rows in groups.items():
        draws = []
        for _ in range(3000):
            draws.append(estimate([cell[rng.integers(len(cell), size=len(cell))] for cell in rows]))
        samples[key] = np.array(draws)
    records = []
    for model, (label, _) in SOLOS.items():
        for width in WIDTHS:
            swarm_cost, swarm_time = estimates[width]
            solo_cost, solo_time = estimates[model]
            sampled_ratios = samples[model] / samples[width]
            supported = sampled_ratios[np.isfinite(sampled_ratios).all(axis=1)]
            low, high = np.quantile(supported, [.025, .975], axis=0)
            records.append(dict(solo=label, solo_mean_score_at_8M_pct=np.mean(solo_scores[model]),
                                swarm_model=MODEL_NAMES['terra'], swarm_agents=width, common_mean_score_pct=TARGET,
                                solo_mean_usd=solo_cost, swarm_mean_usd=swarm_cost,
                                solo_median_active_hours=solo_time, swarm_median_active_hours=swarm_time,
                                ratio_basis='solo / swarm',
                                time_ratio=solo_time/swarm_time, cost_ratio=solo_cost/swarm_cost,
                                time_ratio_lo=low[1], time_ratio_hi=high[1],
                                cost_ratio_lo=low[0], cost_ratio_hi=high[0],
                                bootstrap_supported=len(supported), bootstrap_draws=len(sampled_ratios)))
    return records


def draw(records):
    ink, muted = '#192F41', '#4C626C'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
                         'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted})
    fig, ax = plt.subplots(figsize=(9.4,6.55))
    fig.subplots_adjust(left=.12,right=.96,bottom=.25,top=.76)
    fig.text(.045,.93,'Terra swarms versus stronger solo agents',weight='bold',fontsize=18)
    fig.text(.045,.879,'Git-to-Zig  ·  All six points target a 25% mean test-pass rate.',fontsize=12)
    ax.set(xscale='log',yscale='log',xlim=(.32,5),ylim=(.065,1.25))
    ax.grid(color='#E1E6E8',lw=.8)
    ax.set_axisbelow(True)
    for axis,ticks in [(ax.xaxis,[.4,.5,1,2,4]),(ax.yaxis,[.08,.1,.2,.3,.5,1])]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([f'{t:g}×' for t in ticks]))
        axis.set_minor_locator(NullLocator())
    ax.axvline(1,color='#7D8F96',lw=1.2,ls=(0,(4,3)))
    ax.axhline(1,color='#7D8F96',lw=1.2,ls=(0,(4,3)))
    for label,color in SOLOS.values():
        points=sorted((p for p in records if p['solo']==label),key=lambda p:p['swarm_agents'])
        xs=[p['time_ratio'] for p in points]
        ys=[p['cost_ratio'] for p in points]
        reference_score = points[0]['solo_mean_score_at_8M_pct']
        ax.plot(xs,ys,color=color,marker='o',markeredgecolor='white',markeredgewidth=1.1,
                lw=2.1,ms=8.5,label=f'{label} ({reference_score:.1f}%)',zorder=3)
        for p in points:
            width=p['swarm_agents']
            dx,dy={2:(-12,5),4:(4,-13),8:(5,4)}[width]
            ax.annotate(str(width),(p['time_ratio'],p['cost_ratio']),xytext=(dx,dy),
                        textcoords='offset points',fontsize=10,weight='bold',color=color)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.set_xlabel('Solo time / swarm time',labelpad=8)
    ax.set_ylabel('Solo cost / swarm cost',labelpad=8)
    fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.811),
               ncol=2,frameon=False,handlelength=2.2,columnspacing=2)
    fig.text(.045,.132,'Numbers mark team size. Both lines use the same 2-, 4-, and 8-worker Terra measurements.',fontsize=10)
    fig.text(.045,.093,'Legend percentages show each solo model’s mean score at 8M weighted tokens, a separate capability measure.',
             color=muted,fontsize=8.8)
    fig.text(.045,.059,'Ratios use mean API cost and median active time interpolated between measured budget settings.',
             color=muted,fontsize=8.8)
    fig.text(.045,.024,'Source  Paradigm 3, Git-to-Zig run and price records, November 2026.',color=muted,fontsize=8.8)
    fig.savefig(OUTPUT/'capability-ratios.png',dpi=190,facecolor='white')
    plt.close(fig)


def main(folder):
    groups, solo_scores, swarm_scores = select_runs(folder)
    ratios = build_ratios(groups, solo_scores)
    write_csv('capability-ratios.csv',ratios)
    draw(ratios)
    # Keep the attainability calculation independent of the ratio-plot target.
    summary = []
    for (width,budget,series), scores in sorted(swarm_scores.items()):
        summary.append(dict(system='GPT-6.1 Terra swarm', agents=width, budget_M=budget,
                            series=series or 'original', runs=len(scores), mean_score_pct=np.mean(scores)))
    for model,name in MODEL_NAMES.items():
        scores=solo_scores[model]
        summary.append(dict(system=name, agents=1, budget_M=8., series='plain solo',
                            runs=len(scores), mean_score_pct=np.mean(scores)))
    write_csv('capability-score-support.csv',summary)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    main(parser.parse_args().data)
