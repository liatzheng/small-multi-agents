"""One swarm variant against every solo model: one panel per matched accuracy a, one line per model.

    python3 swarm_figures.py [--root figures/swarm] [--variant tree]

Reads the summary.json that swarm_analysis.py writes for the variant and draws, for every time
measure, solo time / swarm time against solo cost / swarm cost at a = 0.2, 0.3, ..., so the upper
right is where the swarm is both faster and cheaper. A point appears only where both the swarm at
that N and the solo model reach accuracy a. The poster figure is the first four of those panels in
one row, with N as the marker shape.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from swarm_analysis import TIME_NAMES, Table, add_model_seconds, latency_fit, problem_values, read_runs

VARIANTS = {
    "tree": "merges write out their work",
    "tree_notrace": "merges give results only",
    "tree_split_notrace": "key-split merges, results only",
    "tree_split": "key-split merges, write out work",
    "tree_code": "code merge (reference)",
}
LEVELS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
POSTER_LEVELS = (0.2, 0.3, 0.4, 0.5)
# Poster marker per worker count, with the scale that makes each shape look as large as the circle:
# equal area for the square and diamond, a little under it for the triangle, whose points reach
# further. The triangle is the regular polygon, centred on its data point; "^" would hang below it.
SHAPES = {2: ("o", 1.0), 4: ((3, 0, 0), 1.4), 8: ("s", 0.89), 16: ("D", 0.89)}
# One hue per solo model; the thinking mode is the line style. Checked with the dataviz
# validator on all pairs: CVD and normal-vision separation pass, the gold is below 3:1 on white,
# so every line also carries a legend entry and N labels.
MODELS = {
    "qwen3-14b": ("Qwen3 14B", "#00876f"),
    "qwen3-30b-a3b": ("Qwen3 30B A3B", "#b3561d"),
    "qwen3-32b": ("Qwen3 32B", "#2f62a8"),
    "qwen3-235b-a22b-2507": ("Qwen3 235B A22B", "#d9a21b"),
}
THINKING = {"off": ("-", "thinking off"), "on": ((0, (4, 2)), "thinking on"), "none": ("-", "")}
FIGURE_TIMES = ("model_seconds", "wall_seconds", "ideal_time")
TICKS = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
INK, MUTED, GRID = "#111111", "#7a8a99", "#e6e6e6"
DIFFICULTY = "single/qwen3-14b/off"
MIN_PAIRED = 5


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    return plt


def solo_lines(summary, measure, a):
    """{baseline: [(N, solo/swarm time, solo/swarm cost)]} at accuracy a, where both reach it."""
    lines = {}
    for baseline, curves in summary["accuracy_curves"].items():
        points = []
        for n, curve in sorted(curves.items(), key=lambda kv: int(kv[0])):
            if a not in curve["levels"] or measure not in curve["times"]:
                continue
            i = curve["levels"].index(a)
            cost, time = curve["times"][measure]["x"][i], curve["times"][measure]["y"][i]
            if cost is None or time is None or not np.isfinite([cost, time]).all():
                continue
            points.append((int(n), 1 / time, 1 / cost))
        lines[baseline] = points
    return lines


def line_label(model, thinking):
    name, mode = MODELS[model][0], THINKING[thinking][1]
    return f"{name}, {mode}" if mode else name


def ticks(axis, lo, hi):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axis.set_major_locator(FixedLocator([t for t in TICKS if lo <= t <= hi]))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    axis.set_minor_locator(NullLocator())


def figure(panels, title, subtitle, notes, path):
    """panels: [(panel title, {baseline: [(N, x, y)]})], drawn in the reference style."""
    plt = style()
    points = [p for _, lines in panels for pts in lines.values() for p in pts]
    # Each axis spans its own data and 1x; every panel shares them so panels compare directly.
    xlim, ylim = ((min(vals + [1.0]) / 1.4, max(vals + [1.0]) * 1.4)
                  for vals in ([p[1] for p in points], [p[2] for p in points]))
    cols = min(4, len(panels))
    rows = -(-len(panels) // cols)
    # Fixed header and footer in inches, so the title block never collides with the panels.
    head, foot, width, height = 2.15, 1.2, 4.6 * cols, 4.4 * rows + 3.35
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=0.7 / width, right=1 - 0.25 / width, top=1 - head / height,
                        bottom=foot / height, wspace=0.3, hspace=0.38)
    handles = {}
    for ax, (name, lines) in zip(axes.flat, panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.axvline(1, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.axhline(1, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ticks(ax.xaxis, *xlim)
        ticks(ax.yaxis, *ylim)
        for baseline, points in lines.items():
            if not points:
                continue
            _, model, thinking = baseline.split("/")
            color, dash = MODELS[model][1], THINKING[thinking][0]
            label = line_label(model, thinking)
            _, xs, ys = zip(*points)
            hollow = thinking == "on"
            (line,) = ax.plot(xs, ys, color=color, lw=2, ls=dash, marker="o", ms=7,
                              mfc="white" if hollow else color, mec=color, mew=2 if hollow else 0,
                              zorder=3, label=label)
            handles.setdefault(label, line)
            for k, (n, x, y) in enumerate(points):
                ax.annotate(str(n), (x, y), xytext=(-6, 7) if k % 2 == 0 else (6, -13),
                            textcoords="offset points", fontsize=8.5, color=color, ha="center",
                            zorder=4)
        ax.set_title(name, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Solo time / swarm time")
        ax.set_ylabel("Solo cost / swarm cost")
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    shown = [h for h in (line_label(m, t) for m in MODELS for t in THINKING) if h in handles]
    fig.text(0.01, 1 - 0.2 / height, title, fontsize=20, fontweight="bold", va="top")
    fig.text(0.01, 1 - 0.62 / height, subtitle, fontsize=11, va="top")
    fig.legend([handles[h] for h in shown], shown, loc="upper left", ncol=4, fontsize=9,
               bbox_to_anchor=(0.005, 1 - 0.88 / height))
    for i, note in enumerate(notes):
        fig.text(0.01, (0.42 - 0.27 * i) / height, note, fontsize=9.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def title(variant):
    return f"Solo Qwen3 models versus Qwen3-14B swarms, {VARIANTS[variant]}"


def by_accuracy(summary, variant, measure, out):
    """Matched accuracy: one panel per a, ratios of the a-quantiles of tokens and time."""
    panels = [(f"a = {a}", lines) for a in LEVELS
              if any((lines := solo_lines(summary, measure, a)).values())]
    reach = ", ".join(f"N={k.split('N=')[1]} {v['accuracy_3_seed_rule']:.2f}"
                      for k, v in summary["configs"].items()
                      if k.startswith(summary["swarm"] + " N="))
    figure(panels, title(variant),
           f"Matched accuracy a per panel · 100 questions · time: {TIME_NAMES[measure]} · "
           f"swarm accuracy {reach}",
           ["Numbers give the worker count N. Every swarm also runs a planner and merge steps on "
            "Qwen3-14B. A point is missing where the swarm at that N or the solo model never "
            "reaches accuracy a.",
            "Cost is total tokens. Ratios compare the a-quantiles of tokens and time to solve; a "
            "problem counts as solved when most of 3 seeds are correct."],
           out / f"{variant}_by_accuracy_{measure}.png")


def head_to_head(runs, summary, variant, measure, out):
    """Paired: per question both solve, solo / swarm, summarised by the median over questions.

    Panels split the questions into thirds by how many tokens the 14B solo model (thinking off)
    spends on them, the same split for every line.
    """
    swarm = summary["swarm"]
    sizes = sorted(int(k.split("N=")[1]) for k in summary["configs"] if k.startswith(swarm + " N="))
    baselines = list(summary["accuracy_curves"])
    configs = [(swarm, n) for n in sizes] + [(b, 1) for b in baselines + [DIFFICULTY]]
    problems = sorted(set.intersection(*({r["problem_id"] for r in runs
                                          if (r["config"], r["N"]) == c} for c in configs)))

    def values(config, n):
        t = Table(runs, config, n, problems)
        return {m: problem_values(t.correct, v) for m, v in t.values.items()}

    solo = {b: values(b, 1) for b in baselines}
    swarms = {n: values(swarm, n) for n in sizes}
    reference = Table(runs, DIFFICULTY, 1, problems).values["total_tokens"]
    order = np.argsort(np.median(reference, 1))
    thirds = np.array_split(order, 3)
    groups = [("All questions", np.arange(len(problems)))] + list(
        zip(("Easiest third", "Middle third", "Hardest third"), thirds))
    panels, counts = [], []
    for name, rows in groups:
        lines = {}
        for b in baselines:
            points = []
            for n in sizes:
                s, w = solo[b], swarms[n]
                both = rows[np.isfinite(s["total_tokens"][rows]) & np.isfinite(w["total_tokens"][rows])]
                if len(both) < MIN_PAIRED:
                    continue
                counts.append(len(both))
                time = np.exp(np.median(np.log(s[measure][both] / w[measure][both])))
                cost = np.exp(np.median(np.log(s["total_tokens"][both] / w["total_tokens"][both])))
                points.append((n, time, cost))
            lines[b] = points
        panels.append((name, lines))
    figure(panels, title(variant),
           f"Head to head on the questions both solve · time: {TIME_NAMES[measure]} · "
           f"{min(counts)} to {max(counts)} shared questions per point",
           ["Numbers give the worker count N. Each point is the median over shared questions of "
            "solo / swarm, per question. Thirds split by the tokens Qwen3 14B (thinking off) "
            "spends.",
            "A question is solved when most seeds are correct (swarm 3, solo all 16); its value is "
            f"the median over correct seeds. Points with fewer than {MIN_PAIRED} shared questions "
            "are left out."],
           out / f"{variant}_head_to_head_{measure}.png")


def marker(n, hollow=False):
    """Plot keywords for the marker of worker count N: the shape says which N.

    A filled marker carries a white ring and a hollow one a stroke, both centred on the outline,
    so each is sized to show the same extent.
    """
    shape, scale = SHAPES[n]
    size, ring, stroke = 7 * scale, 0.8, 1.2
    if hollow:
        return {"marker": shape, "ms": size - stroke, "mfc": "white", "mew": stroke}
    return {"marker": shape, "ms": size + ring, "mec": "white", "mew": ring}


def poster(summary, variant, measure, out, levels=POSTER_LEVELS):
    """One row of matched-accuracy panels for the poster: N is the marker shape, not a label."""
    plt = style()
    from matplotlib.lines import Line2D
    panels = [(a, lines) for a in levels
              if any((lines := solo_lines(summary, measure, a)).values())]
    points = [p for _, lines in panels for pts in lines.values() for p in pts]
    xlim, ylim = ((min(vals + [1.0]) / 1.3, max(vals + [1.0]) * 1.3)
                  for vals in ([p[1] for p in points], [p[2] for p in points]))
    # A decade is as long on x as on y, so a line's slope is the tokens paid for the speed gained.
    side = 2.5
    tall = side * np.log(ylim[1] / ylim[0]) / np.log(xlim[1] / xlim[0])
    # The worker key shares the legend row when four panels make the figure wide enough for both.
    one_row = len(panels) >= 4
    left, gap, right, head, foot = 0.9, 0.22, 0.12, 1.0 if one_row else 1.25, 0.55
    width, height = left + len(panels) * (side + gap) - gap + right, head + tall + foot
    edge = 0.1 / width
    with plt.rc_context({"font.size": 9.5, "axes.edgecolor": MUTED, "grid.linewidth": 0.6}):
        fig = plt.figure(figsize=(width, height))
        for i, (a, lines) in enumerate(panels):
            ax = fig.add_axes([(left + i * (side + gap)) / width, foot / height,
                               side / width, tall / height])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.axvline(1, color=MUTED, lw=0.9, zorder=1)
            ax.axhline(1, color=MUTED, lw=0.9, zorder=1)
            ticks(ax.xaxis, *xlim)
            ticks(ax.yaxis, *ylim)
            ax.tick_params(length=3, color=MUTED, labelleft=i == 0)
            for baseline, pts in lines.items():
                if not pts:
                    continue
                _, model, thinking = baseline.split("/")
                color = MODELS[model][1]
                ax.plot([p[1] for p in pts], [p[2] for p in pts], color=color, lw=1.5, zorder=2)
                for n, x, y in pts:
                    ax.plot(x, y, ls="none", color=color, zorder=3, **marker(n, thinking == "on"))
            ax.set_title(f"Accuracy {a}", loc="left", fontsize=10.5, fontweight="bold")
        # The arrows sit in the axis labels, where no data can run into them; rotated, the y
        # label's arrow points up.
        fig.axes[0].set_ylabel("Solo tokens / swarm tokens\n(→ swarm cheaper)")
        fig.text((left + (width - left - right) / 2) / width, 0.17 / height,
                 "Solo time / swarm time  (→ swarm faster)", ha="center")
        shown = {tuple(b.split("/")[1:]) for _, lines in panels for b, pts in lines.items() if pts}
        sizes = sorted({p[0] for p in points})
        # A model's key is a bare line, so that no shape in it reads as a worker count.
        keys = [Line2D([], [], color=color, lw=2.5, label=name)
                for model, (name, color) in MODELS.items() if any(m == model for m, _ in shown)]
        if any(t == "on" for _, t in shown):
            keys += [Line2D([], [], color=INK, ls="none", label="thinking off", **marker(sizes[0])),
                     Line2D([], [], color=INK, ls="none", label="thinking on",
                            **marker(sizes[0], hollow=True))]
        workers = [Line2D([], [], ls="none", color=MUTED, **marker(n),
                          label=f"{n} workers" if n == sizes[-1] else str(n)) for n in sizes]
        row = {"fontsize": 9, "borderaxespad": 0, "borderpad": 0, "handletextpad": 0.5}
        fig.legend(handles=keys, loc="upper left", ncol=len(keys), columnspacing=1.4,
                   bbox_to_anchor=(edge, 1 - 0.5 / height), **row)
        fig.legend(handles=workers, loc="upper right" if one_row else "upper left",
                   ncol=len(workers), columnspacing=0.9, **row,
                   bbox_to_anchor=(1 - right / width, 1 - 0.5 / height) if one_row
                   else (edge, 1 - 0.75 / height))
        fig.text(edge, 1 - 0.1 / height, "Solo Qwen3 models against Qwen3-14B swarms at "
                 "matched accuracy", fontsize=13, fontweight="bold", va="top")
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"{variant}_poster_{measure}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("figures/swarm"),
                        help="directory holding one swarm_analysis.py output folder per variant")
    parser.add_argument("--variant", choices=VARIANTS, default="tree")
    parser.add_argument("--runs", nargs="+", type=Path,
                        help="run logs for the head-to-head figures (default: results/swarm/single "
                             "and results/swarm/VARIANT)")
    parser.add_argument("--calibration", nargs="+", type=Path,
                        default=[Path("results/swarm_calibration")],
                        help="serial runs for model_seconds, as in swarm_analysis.py")
    args = parser.parse_args()
    summary = json.loads((args.root / args.variant / "summary.json").read_text())
    runs = read_runs(args.runs or [Path("results/swarm/single"),
                                   Path("results/swarm") / args.variant])
    add_model_seconds(runs, latency_fit(read_runs(args.calibration)))
    for measure in FIGURE_TIMES:
        by_accuracy(summary, args.variant, measure, args.root)
        head_to_head(runs, summary, args.variant, measure, args.root)
        poster(summary, args.variant, measure, args.root)


if __name__ == "__main__":
    main()
