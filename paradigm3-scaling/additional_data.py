"""Additional Paradigm 3 observations. Run with the authors' data directory as argument.

An individual plain-prompt no-talk control is one Sol run. budget_M is a pool
label in these rows. per_agent_M gives that individual's planned budget.
Compare means of individual scores and costs, and medians of active duration.
Git-to-Zig fits interpolate log cost and log median hours between adjacent
mean terminal scores separately for each configuration, without extrapolation.
The Terra interpolation uses the original build and data from the previous fit.
Single-budget patched Terra reruns are kept as measured points in their own rows.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from fit import budget_fit, read_csv, run_costs, summarize, write_csv


def collect_groups(runs, costs):
    groups = defaultdict(list)
    builds = defaultdict(set)
    for row in runs:
        if row['counted'] != '1':
            continue
        if (row['model'], row['setup'], row['variant']) == ('sol', 'notalk', 'plain prompt'):
            label = 'Sol individual control'
            size = 1
            budget = float(row['per_agent_M'])
        elif row['model'] == 'terra' and row['setup'] == 'board':
            label = 'Terra team' if not row['series'] else 'Terra team rerun'
            size = int(row['team_size'])
            budget = float(row['budget_M'])
        else:
            continue
        key = (row['task'], label, size, budget)
        builds[key].add(row['codex'])
        groups[key].append([float(row['final']), float(row['weighted_tokens_M']),
                            costs[row['run']], float(row['active_hours']), float(row['elapsed_hours'])])
    cells = {}
    endpoints = []
    for (task, label, n, budget), values in sorted(groups.items()):
        key = (task, label, n, budget)
        summary = summarize(np.asarray(values))
        cells[key] = summary
        score, tokens, usd, hours, elapsed = summary
        endpoints.append(dict(task=task, system=label, active_agents=n, planned_weighted_M=budget,
                              runs=len(values), mean_score=score, mean_spent_weighted_M=tokens,
                              mean_api_usd=usd, median_active_hours=hours, median_elapsed_hours=elapsed,
                              build=' + '.join(sorted(builds[key]))))
    return cells, endpoints


def git_fit(cells):
    targets = np.array([24., 25., 28., 30., 31.])
    fitted = {}
    for size in (1, 2, 4, 8):
        label = 'Sol individual control' if size == 1 else 'Terra team'
        budgets = (1., 2., 4.) if size == 1 else (2., 8., 32.)
        values = np.stack([cells['gitzig', label, size, b] for b in budgets])
        fitted[size] = budget_fit(values[:, 0], values[:, 1:4], targets)
    result = []
    for j, target in enumerate(targets):
        _, sol_cost, sol_time = fitted[1][j]
        for size, points in fitted.items():
            tokens, usd, hours = points[j]
            if np.isfinite(hours):
                result.append(dict(mean_test_pass_pct=target, model='Sol' if size == 1 else 'Terra',
                                   agents=size, estimated_weighted_M=tokens, estimated_usd=usd,
                                   estimated_median_active_hours=hours, cost_multiple_vs_sol=usd/sol_cost,
                                   speedup_vs_sol=sol_time/hours))
    return result


def takehome_check(folder, runs, costs):
    # Use the tightest endpoint floor that every Terra run satisfies, with lower cycles better.
    teams = [r for r in runs if r['task'] == 'perf' and r['counted'] == '1'
             and r['model'] == 'terra' and r['setup'] == 'board']
    cutoff = max(float(r['final']) for r in teams)
    sol = [r for r in runs if r['task'] == 'perf' and r['counted'] == '1'
           and r['model'] == 'sol' and r['setup'] == 'solo' and float(r['budget_M']) == 8.]
    events = defaultdict(list)
    for e in read_csv(folder, 'score_events'):
        if float(e['score']) <= cutoff:
            events[e['run']].append((float(e['active_hours']), float(e['weighted_tokens']) / 1e6))
    results = []
    for size in (1, 2, 4, 8):
        if size == 1:
            selected = sol
            hits = [min(events[r['run']]) for r in selected]
            hours, tokens = np.asarray(hits).T
            usd = [costs[r['run']] * b / float(r['weighted_tokens_M'])
                   for b, r in zip(tokens, selected)]
        else:
            selected = [r for r in teams if int(r['team_size']) == size]
            hours = [float(r['active_hours']) for r in selected]
            usd = [costs[r['run']] for r in selected]
        results.append(dict(target_max_cycles=cutoff, model='Sol' if size == 1 else 'Terra',
                            agents=size, runs=len(selected), median_active_hours=np.median(hours),
                            mean_estimated_api_usd=np.mean(usd),
                            interpretation=('first logged qualifying checkpoint, prorated dollars'
                                            if size == 1 else 'run endpoint, upper bound on time and cost to target')))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    folder = parser.parse_args().data
    runs = read_csv(folder, 'runs')
    costs = run_costs(folder)
    cells, endpoints = collect_groups(runs, costs)
    write_csv('additional-endpoints.csv', endpoints)
    write_csv('endpoint-only-fit.csv', git_fit(cells))
    write_csv('takehome-check.csv', takehome_check(folder, runs, costs))
