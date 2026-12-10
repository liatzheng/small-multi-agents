"""Pilot of the swarm analysis on existing one-seed Gemma 3 logs: python3 swarm_pilot.py [--out DIR]

The swarm is tree_mergeable with Gemma 3 12B, which gives every store its own worker, so
N = stores = workers and each N is a different problem width. Ratios at a given N compare the
swarm with a single agent on the same problems, but a trend over N mixes swarm size with
problem width. Every system ran one seed, so both sides use one seed per problem. Wall time
is critical_seconds (the slowest call of each round, summed) and ideal time is
critical_output_tokens.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from swarm_analysis import (TARGETS, Draws, Single, Table, accuracy_curve, compare,
                            fit_draws, fit_lambda, jsonable, plot_accuracy_curves,
                            plot_diagnostic, plot_size_curves, quantiles, side, summarize,
                            time_agreement)

RESULTS = Path(__file__).resolve().parents[1] / "results"
# The old logs have only these two time measures.
TIMES = ("wall_seconds", "ideal_time")
WIDTHS = (4, 8, 16, 32)
SWARM = "tree_mergeable/gemma-3-12b"
SINGLE_12B, SINGLE_27B = "single/gemma-3-12b", "single/gemma-3-27b"
ENSEMBLE = "ensemble_trace/gemma-3-12b"
# ledger_merge has no ensemble_trace; its `ensemble` used the plain answer prompt rather than
# the trace prompt of single_agent_trace, so it is left out.
FAMILIES = {
    "main": {"dir": RESULTS / "ledger_trace", "ensemble": True},
    "merge": {"dir": RESULTS / "ledger_merge", "ensemble": False},
}
SOURCES = ((SWARM, "gemma-3-12b-it", "tree_mergeable", None),
           (SINGLE_12B, "gemma-3-12b-it", "single_agent_trace", 1),
           (SINGLE_27B, "gemma-3-27b-it", "single_agent_trace", 1),
           (ENSEMBLE, "gemma-3-12b-it", "ensemble_trace", 3))
SWARM_LABEL = "tree_mergeable 12B (N = stores)"


def convert(family, path, config, n):
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        runs.append({"problem_id": f"{family}-{r['width']}-{r['group_id']}-{r['question_type']}",
                     "config": config, "N": r["width"] if n is None else n, "seed": r["seed"],
                     "width": r["width"], "final_answer": r["prediction"],
                     "correct": r["correct"], "total_tokens": r["total_tokens"],
                     "wall_seconds": r["critical_seconds"],
                     "ideal_time": r["critical_output_tokens"], "status": r["status"]})
    return runs


def point_entry(point, boot):
    return {m: {"x": point["total_tokens"].tolist(), "y": point[m].tolist(),
                "x_ci": summarize(boot["total_tokens"]), "y_ci": summarize(boot[m])}
            for m in TIMES}


def family_summary(family, spec, boot):
    runs = []
    for config, model, system, n in SOURCES:
        if config == ENSEMBLE and not spec["ensemble"]:
            continue
        runs += convert(family, spec["dir"] / model / "b32000" / f"{system}.jsonl", config, n)
    baselines = (SINGLE_12B, SINGLE_27B)
    summary = {"family": family, "swarm": SWARM_LABEL, "ensemble": SINGLE_12B,
               "measured_ensemble": "ensemble_trace 12B, 3 attempts, vote (measured)",
               "configs": {}, "accuracy_curves": {b: {} for b in baselines},
               "sizes": {b: {"swarm": {}, "ensemble": {}, "measured_ensemble": {}, "fits": {}}
                         for b in baselines},
               "diagnostic": {}}
    boots = {b: {} for b in baselines}
    for w in WIDTHS:
        problems = sorted({r["problem_id"] for r in runs if r["width"] == w})
        width_runs = [r for r in runs if r["width"] == w]
        swarm = Table(width_runs, SWARM, w, problems)
        draws = Draws(len(problems), 1, boot, 0, take=1)
        ensemble = Table(width_runs, ENSEMBLE, 3, problems) if spec["ensemble"] else None
        levels = np.round(np.arange(0.01, 1 + 1e-9, 0.01), 2)
        diag = {}
        for name, table in [(SWARM, swarm), *((b, Table(width_runs, b, 1, problems))
                                              for b in baselines)]:
            acc = float(np.isfinite(side(table)["total_tokens"]).mean())
            summary["configs"][f"{name} w={w}"] = {
                "problems": len(problems), "accuracy": acc,
                "median_tokens": float(np.median(table.values["total_tokens"])),
                "median_wall_seconds": float(np.median(table.values["wall_seconds"])),
                "median_ideal_time": float(np.median(table.values["ideal_time"]))}
            key = f"{SWARM_LABEL} N={w}" if name == SWARM else name
            diag[key] = {"levels": levels.tolist(),
                         "tokens": quantiles(side(table)["total_tokens"], levels)[0].tolist()}
        summary["diagnostic"][w] = diag
        for b in baselines:
            single = Single(Table(width_runs, b, 1, problems), draws)
            summary["accuracy_curves"][b][w] = accuracy_curve(swarm, single, draws)
            point, boots[b][w] = compare(swarm, single, TARGETS, draws)
            summary["sizes"][b]["swarm"][w] = point_entry(point, boots[b][w])
            if ensemble is not None:
                summary["sizes"][b]["measured_ensemble"][f"ens w={w}"] = point_entry(
                    *compare(ensemble, single, TARGETS, draws))
    for b in baselines:
        intercept = b != SINGLE_12B
        sw = summary["sizes"][b]["swarm"]
        for m in TIMES:
            summary["sizes"][b]["fits"][m] = {}
            for i, a in enumerate(TARGETS):
                xs = np.array([boots[b][w]["total_tokens"][:, i] for w in WIDTHS]).T
                ys = np.array([boots[b][w][m][:, i] for w in WIDTHS]).T
                fit = fit_lambda(WIDTHS, [sw[w][m]["x"][i] for w in WIDTHS],
                                 [sw[w][m]["y"][i] for w in WIDTHS], intercept)
                summary["sizes"][b]["fits"][m][a] = {
                    "swarm": {**fit, "draws": fit_draws(WIDTHS, xs, ys, intercept)}}
    summary["times"] = list(TIMES)
    summary["time_agreement"] = time_agreement(summary["accuracy_curves"], WIDTHS)
    return summary


def report(summary):
    print(f"== {summary['family']}")
    for name, c in summary["configs"].items():
        print(f"  {name}: accuracy {c['accuracy']:.2f}, median {c['median_tokens']:.0f} tokens, "
              f"{c['median_wall_seconds']:.0f}s wall, {c['median_ideal_time']:.0f} ideal")
    for b, curves in summary["accuracy_curves"].items():
        for w, c in curves.items():
            span = f"{c['levels'][0]:.2f}-{c['levels'][-1]:.2f}" if c["levels"] else "empty"
            print(f"  usable a vs {b}, w={w}: {span}")
        for w, e in summary["sizes"][b]["swarm"].items():
            for m in TIMES:
                print(f"  {b} w={w} {m}: cost {np.round(e[m]['x'], 2).tolist()}, "
                      f"time {np.round(e[m]['y'], 2).tolist()} at a={list(TARGETS)}")
        for m, by_a in summary["sizes"][b]["fits"].items():
            for a, f in by_a.items():
                f, d = f["swarm"], f["swarm"]["draws"]
                if f["time"] is None:
                    print(f"  fit vs {b} {m} a={a}: too few points ({f['points']})")
                    continue
                ci = {k: f"[{d[k]['lo']:.2f}, {d[k]['hi']:.2f}]" if d[k] else "n/a"
                      for k in ("time", "cost")}
                print(f"  fit vs {b} {m} a={a}: lambda_time {f['time']:.2f} {ci['time']}, "
                      f"lambda_cost {f['cost']:.2f} {ci['cost']}, {f['points']} widths")
    for t in summary["time_agreement"]:
        print(f"  wall vs ideal, {t['baseline']} w={t['N']} a={t['a']}: {t['ratio']:.2f} vs "
              f"{t['ideal_ratio']:.2f}, worst {t['factor']:.2f}x, median {t['median_factor']:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures" / "swarm_pilot")
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()
    for family, spec in FAMILIES.items():
        summary = family_summary(family, spec, args.boot)
        out = args.out / family
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(jsonable(summary)))
        report(summary)
        for b in summary["accuracy_curves"]:
            plot_accuracy_curves(summary, b, out)
            plot_size_curves(summary, b, out)
        for w in WIDTHS:
            plot_diagnostic({**summary, "diagnostic": summary["diagnostic"][w],
                             "swarm": f"tree_mergeable 12B on {w} stores (N = {w})"},
                            [SINGLE_12B, SINGLE_27B], out, name=f"plot3_diagnostic_w{w}")
        print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
