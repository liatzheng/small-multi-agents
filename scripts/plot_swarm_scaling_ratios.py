import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from run_swarm import problem_id, read_problems
from swarm_analysis import Table, quantiles, side, subsets

RUNS = ROOT / "results/qwen-gemma-2-4-8-16"
WORKERS = {2: "o", 4: "^", 8: "s", 16: "D"}
LEVELS = (.10, .20, .30, .40, .50, .60, .70, .80)
MIN_SUPPORT = .90
METRICS = ("wall_seconds", "total_tokens")
BASELINES = {
    "qwen": ("Qwen3 14B", {
        "qwen3-30b-a3b": "Qwen3 30B A3B",
        "qwen3-32b": "Qwen3 32B",
        "qwen3-235b-a22b-2507": "Qwen3 235B A22B",
    }),
    "gemma": ("Gemma 3 12B", {
        "gemma-3-27b-it": "Gemma 3 27B",
        "gemma-4-26b-a4b-it": "Gemma 4 26B A4B",
        "gemma-4-31b-it": "Gemma 4 31B",
    }),
}


def summarize(directory, config, workers, corpus, seeds, draws):
    rows = []
    for seed in range(seeds):
        path = directory / f"seed{seed}.jsonl"
        seen = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["problem_id"]
            if key not in corpus:
                continue
            if (key in seen or (row["config"], row["N"], row["seed"]) != (config, workers, seed)
                    or any(row[field] != corpus[key][field]
                           for field in ("question", "stores", "answer"))):
                raise ValueError(f"Inconsistent record {path}: {key}")
            seen.add(key)
            row.setdefault("final_answer", row.get("prediction"))
            rows.append(row)
        if seen != corpus.keys():
            raise ValueError(f"Incomplete corpus: {path}")
    values = side(Table(rows, config, workers, sorted(corpus)), draws)
    samples = np.stack([quantiles(values[metric], LEVELS) for metric in METRICS], axis=-1)
    support = np.isfinite(samples).all(axis=-1).mean(axis=0)
    return np.median(samples, axis=0), support


def collect(family, solo_root, models, corpus, seeds, extra_solo, swarm_root=RUNS):
    draws = subsets(np.random.default_rng(0), 2000, len(corpus), seeds, 3) if seeds > 3 else None
    swarms = {workers: summarize(swarm_root / family / f"n{workers}", family, workers, corpus, 3, None)
              for workers in WORKERS}
    rows = []
    excluded = []
    styles = {}
    for index, (model, label) in enumerate(models.items()):
        for mode in ("none", "off", "on"):
            config = f"single/{model}/{mode}"
            root, note = extra_solo.get(config, (solo_root, ""))
            directory = root / f"{model}_{mode}" / "n1"
            if not directory.is_dir():
                continue
            name = label if mode == "none" else f"{label} ({mode})"
            styles[config] = (f"{name} — {note}" if note else name,
                              f"C{index}", "--" if mode == "on" else "-")
            solo, solo_support = summarize(directory, config, 1, corpus, seeds, draws)
            for workers, (swarm, swarm_support) in swarms.items():
                for level, numerator, denominator, solo_rate, swarm_rate in zip(
                        LEVELS, solo, swarm, solo_support, swarm_support):
                    point = dict(solo=config, workers=workers, accuracy=level,
                                 route_note=note,
                                 solo_support=solo_rate, swarm_support=swarm_rate)
                    if min(solo_rate, swarm_rate) < MIN_SUPPORT:
                        excluded.append(point)
                        continue
                    rows.append(dict(**point,
                                     solo_seconds=numerator[0], swarm_seconds=denominator[0],
                                     solo_tokens=numerator[1], swarm_tokens=denominator[1],
                                     time_ratio=numerator[0] / denominator[0],
                                     token_ratio=numerator[1] / denominator[1]))
    return rows, styles, excluded


def plot(family, title, rows, styles, output, limits, historical):
    figure, axes = plt.subplots(2, 4, figsize=(15, 8), sharex=True, sharey=True)
    figure.subplots_adjust(left=.075, right=.98, bottom=.15, top=.79, wspace=.17, hspace=.36)
    figure.suptitle(f"{title} swarms vs. larger solo models", fontsize=21, y=.975)
    for axis, level in zip(axes.flat, LEVELS):
        axis.set(title=f"{level:.0%} matched accuracy", xscale="log", yscale="log",
                 xlim=limits[0], ylim=limits[1])
        axis.grid(alpha=.2)
        axis.axvline(1, color="0.5", linestyle=":", linewidth=1)
        axis.axhline(1, color="0.5", linestyle=":", linewidth=1)
        panel = [row for row in rows if row["accuracy"] == level]
        if not panel:
            axis.text(.5, .5, "No shared support", transform=axis.transAxes, ha="center")
        for config, (_, color, line) in styles.items():
            by_worker = {row["workers"]: row for row in panel if row["solo"] == config}
            axis.plot([by_worker.get(workers, {}).get("time_ratio", np.nan) for workers in WORKERS],
                      [by_worker.get(workers, {}).get("token_ratio", np.nan) for workers in WORKERS],
                      color=color, linestyle=line)
            for row in by_worker.values():
                axis.scatter(row["time_ratio"], row["token_ratio"], color=color,
                             marker=WORKERS[row["workers"]], s=38, zorder=3)
    legend = [Line2D([], [], color=color, linestyle=line, label=label)
              for label, color, line in styles.values()]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .925), ncol=3, frameon=False)
    figure.legend(handles=[Line2D([], [], color="black", marker=marker, linestyle="none",
                                  label=f"{workers} workers") for workers, marker in WORKERS.items()],
                  loc="upper center", bbox_to_anchor=(.5, .855), ncol=4, frameon=False)
    figure.supxlabel("Solo wall time / swarm wall time", y=.09)
    figure.supylabel("Solo total tokens / swarm total tokens", x=.012)
    support = ("The swarm and at least 90% of solo seed resamples must reach the target."
               if historical else "Both configurations must reach the target.")
    provenance = ("Historical solo runs differ in serving settings." if historical
                  else "Shared harness; serving routes and precision may differ by checkpoint.")
    figure.text(.075, .05, f"Above 1 favors the swarm. {support}", fontsize=10)
    figure.text(.075, .025, f"100 questions; at least 2 of 3 seeds correct. {provenance}", fontsize=10)
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{family}-matched-accuracy.{extension}", dpi=170)
    plt.close(figure)


def supplemental_baselines(primary):
    return {
        "single/gemma-4-26b-a4b-it/off": (
            primary.with_name(primary.name + "-cloudflare") / "single", "Cloudflare; cross-provider"),
        "single/qwen3-32b/off": (
            primary.with_name(primary.name + "-qwen32") / "single", "16,384 output-token cap"),
    }


def main(solo_root=None, extra_solo=None, swarm_root=RUNS, output=None):
    problems = read_problems(ROOT / "results/swarm/problems.jsonl")
    corpus = {problem_id(problem): problem for problem in problems}
    if len(corpus) != 100:
        raise ValueError("Expected the 100-question swarm corpus")
    primary = swarm_root.with_name(swarm_root.name + "-solo")
    solo_root = solo_root or primary / "single"
    extra_solo = supplemental_baselines(primary) if extra_solo is None else extra_solo
    output = output or swarm_root / "matched-accuracy-solo-rerun"
    output.mkdir(parents=True, exist_ok=True)
    results = {family: (title, *collect(family, solo_root, models, corpus, 3, extra_solo, swarm_root))
               for family, (title, models) in BASELINES.items()}
    limits = []
    for metric in ("time_ratio", "token_ratio"):
        values = [1, *(row[metric] for _, rows, _, _ in results.values() for row in rows)]
        limits.append((min(values) / 1.2, max(values) * 1.2))
    for family, (title, rows, styles, excluded) in results.items():
        if not rows:
            print(f"{family}: no supported points to plot")
            continue
        plot(family, title, rows, styles, output, limits, historical=False)
        with (output / f"{family}-matched-accuracy.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (output / f"{family}-excluded-points.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("solo", "workers", "accuracy", "route_note",
                                                        "solo_support", "swarm_support"))
            writer.writeheader()
            writer.writerows(excluded)
        print(f"{family}: {len(rows)} points, {len(excluded)} excluded; "
              f"workers {sorted({row['workers'] for row in rows})}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate matched-accuracy ratio plots")
    parser.add_argument("--swarm-root", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/matched-accuracy-plots")
    args = parser.parse_args()
    main(swarm_root=args.swarm_root, output=args.output)
