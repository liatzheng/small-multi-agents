"""Draw the poster figures from the result files: python3 make_figures.py [--out figures].

Every figure uses the main set (12B, 32k, agents doing every merge) unless its title says
otherwise. Intervals are a paired cluster bootstrap over (stores, group), as in the worklog.
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRACE = RESULTS / "ledger_trace/gemma-3-12b-it/b32000"
NONE = RESULTS / "ledger_min/gemma-3-12b-it/b32000"
NO_BUDGET = RESULTS / "ledger_v2/{}/gemma-3-12b-it/b10000000"
HAIKU = RESULTS / "ledger_haiku/{}/claude-haiku-5.5/b32000/single_agent_trace.jsonl"
SHAPE8 = RESULTS / "ledger_shape8"
SETS = ("main", "merge")
WIDTHS = (4, 8, 16, 32)
QUESTIONS = (("total", "Total"), ("average", "Average"), ("customer_totals", "Customer totals"))

# Categorical slots 1-3 of the reference palette, validated for adjacent and all pairs; the
# third is below 3:1 on the surface, so every series is labelled directly.
SINGLE, LEADER, ORACLE = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e7e6e2"
SYSTEMS = (("single_agent", "Single agent", SINGLE),
           ("hierarchy_tree", "Team, own plan", LEADER),
           ("hierarchy_tree_reconstruct", "Team, correct plan", ORACLE))
# Marker shape repeats each system's identity, so it never rests on color alone.
MARKERS = {"single_agent": "o", "hierarchy_tree": "s", "hierarchy_tree_reconstruct": "^"}

plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


def load(path):
    return [json.loads(line) for line in open(path)]


def keyed(rows):
    return {(r["width"], r["group_id"], r["question_type"]): r for r in rows}


def bootstrap(series, draws=5000, seed=0):
    """Means and 95% intervals for each named {key: accuracy} map, resampling (width, group).

    Keys end in the question type; everything before it names the cluster, so keys may carry a
    leading set name to pool question sets.
    """
    keys = sorted(set.intersection(*(set(s) for s in series.values())))
    clusters = defaultdict(list)
    for k in keys:
        clusters[k[:-1]].append(k)
    names = sorted(clusters)
    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(draws):
        flat = [k for _ in names for k in clusters[rng.choice(names)]]
        for label, s in series.items():
            samples[label].append(sum(s[k] for k in flat) / len(flat))
    out = {}
    for label, s in series.items():
        v = sorted(samples[label])
        out[label] = (sum(s[k] for k in keys) / len(keys), v[int(0.025 * draws)], v[int(0.975 * draws) - 1])
    return out


def by_width(rows, question=None):
    acc = defaultdict(list)
    for r in rows:
        if question is None or r["question_type"] == question:
            acc[r["width"]].append(r["target_accuracy"])
    return [statistics.mean(acc[w]) for w in WIDTHS]


def save(fig, out, name, note):
    # Below everything; bbox_inches="tight" grows the canvas to keep it.
    fig.text(0.01, -0.06, note, color=MUTED, fontsize=8.5, ha="left", va="top")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def headline(out):
    """Dot and interval per system: what splitting can give, and how much a self-planned team gets."""
    rows = {name: keyed(load(TRACE / f"{name}_trace.jsonl")) for name, _, _ in SYSTEMS}
    rows["peers_tree"] = keyed(load(TRACE / "peers_tree_trace.jsonl"))
    stats = bootstrap({k: {kk: r["target_accuracy"] for kk, r in v.items()} for k, v in rows.items()})
    order = [("single_agent", "Single agent", SINGLE), ("peers_tree", "Team, peers vote on a plan", MUTED),
             ("hierarchy_tree", "Team, leader writes the plan", LEADER),
             ("hierarchy_tree_reconstruct", "Team, given the correct plan", ORACLE)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for y, (key, label, color) in enumerate(order):
        m, lo, hi = stats[key]
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(m, y, "o", color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(hi + 0.015, y, f"{m:.2f}", va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(order)), [label for _, label, _ in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy (mean over 360 problems, 95% interval)")
    ax.set_title("Over one 12B agent, a self-planned team gains 0.09; a correct plan gains 0.35")
    save(fig, out, "fig1_headline",
         "Main set, Gemma 3 12B, 32k tokens, generic show-your-work prompt, agents do every merge.")


def width_panels(out):
    """Accuracy against the number of stores, one panel per question type."""
    rows = {name: load(TRACE / f"{name}_trace.jsonl") for name, _, _ in SYSTEMS}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, (question, title) in zip(axes, QUESTIONS):
        for name, label, color in SYSTEMS:
            ys = by_width(rows[name], question)
            ax.plot(range(4), ys, color=color, linewidth=2, marker=MARKERS[name], markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
        ax.set_xticks(range(4), [str(w) for w in WIDTHS])
        ax.set_xlabel("Stores")
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(title)
    axes[0].set_ylabel("Accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("The single agent fails from 16 stores; the team holds further, but not at 32",
                 x=0.01, ha="left",
                 y=1.13, fontsize=12, fontweight="bold", color=INK)
    save(fig, out, "fig2_by_width", "30 problems per point. Same setup as figure 1.")


def trace_ablation(out):
    """Slope chart: the same systems with no method in any prompt and with the generic trace."""
    pairs = []
    for name, label, color in SYSTEMS:
        none = statistics.mean(r["target_accuracy"] for r in load(NONE / f"{name}_min.jsonl"))
        trace = statistics.mean(r["target_accuracy"] for r in load(TRACE / f"{name}_trace.jsonl"))
        pairs.append((label, color, none, trace))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for label, color, none, trace in pairs:
        ax.plot([0, 1], [none, trace], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(-0.04, none, f"{none:.2f}", ha="right", va="center", color=INK)
        ax.text(1.04, trace, f"{trace:.2f}  {label}", ha="left", va="center", color=INK)
    ax.set_xticks([0, 1], ["No method in any prompt", "Generic \"show your work\""])
    ax.set_xlim(-0.35, 1.9)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Teams need workers that show their work")
    save(fig, out, "fig3_show_your_work",
         "Main set, 12B, 32k. One sentence for workers, mergers, and the single agent; nothing task-specific.")


def where_lost(out):
    """For the correct-plan team: are all the workers' reports right, and is the team right?"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), sharey=True)
    for ax, (path, title) in zip(axes, ((NONE / "hierarchy_tree_reconstruct_min.jsonl", "No method"),
                                        (TRACE / "hierarchy_tree_reconstruct_trace.jsonl",
                                         "Show your work"))):
        rows = load(path)
        reports = [statistics.mean(r["code_merge_correct"] for r in rows if r["width"] == w) for w in WIDTHS]
        team = [statistics.mean(r["correct"] for r in rows if r["width"] == w) for w in WIDTHS]
        ax.plot(range(4), reports, color=SINGLE, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, label="Every worker's report is right")
        ax.plot(range(4), team, color=LEADER, linewidth=2, marker="s", markersize=7,
                markeredgecolor=SURFACE, label="Team's answer is right")
        ax.set_xticks(range(4), [str(w) for w in WIDTHS])
        ax.set_xlabel("Stores")
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(title)
    axes[0].set_ylabel("Share of problems")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("The team is right when its workers are: merging is not the limit", x=0.01,
                 ha="left", y=1.13, fontsize=12, fontweight="bold", color=INK)
    save(fig, out, "fig4_workers_not_merge",
         "Team given the correct plan, tree of merger agents, main set, 12B, 32k. All question types pooled.")


def time_accuracy(out):
    """Accuracy against the critical path (output tokens that must be generated in sequence)."""
    points = [("single_agent_trace", "Single agent"), ("peers_tree_trace", "Peers vote on a plan"),
              ("hierarchy_json_tree_trace", "Leader, JSON messages"),
              ("hierarchy_tree_trace", "Leader, prose plan"),
              ("hierarchy_tree_reconstruct_trace", "Correct plan")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name, label in points:
        rows = load(TRACE / f"{name}.jsonl")
        x = statistics.median(r["critical_output_tokens"] for r in rows)
        y = statistics.mean(r["target_accuracy"] for r in rows)
        ax.plot(x, y, "o", color=SINGLE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(label, (x, y), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK)
    ax.set_xlim(500, 2000)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("Critical path (median output tokens generated in sequence)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Every team is slower than the single agent; only two are more accurate")
    save(fig, out, "fig5_time", "Main set, 12B, 32k, show-your-work prompt, agents do every merge.")


def accuracies(path, tag=()):
    return {tag + (r["width"], r["group_id"], r["question_type"]): r["target_accuracy"] for r in load(path)}


def shape8(name, model="gemma-3-12b-it"):
    """One system on the 8-row shape set, both question sets, 16 stores at 32k and 32 at 64k."""
    out = {}
    for s in SETS:
        for budget in ("b32000", "b64000"):
            out |= accuracies(SHAPE8 / s / model / budget / f"{name}.jsonl", (s,))
    return out


def paired(a, b):
    """Mean of a - b over shared problems, with its bootstrap interval."""
    return bootstrap({"d": {k: a[k] - b[k] for k in set(a) & set(b)}})["d"]


def hierarchies(out):
    """Dot and interval per organisation, where the single agent breaks (16 and 32 stores)."""
    order = [("hierarchy_tree_reconstruct_trace", "Correct plan, tree of mergers", ORACLE),
             ("hierarchy_reconstruct_trace", "Correct plan, one merger", ORACLE),
             ("tree_mergeable", "Leader, tree of mergers, merge rules", LEADER),
             ("hierarchy_tree_trace", "Leader, tree of mergers", LEADER),
             ("hierarchy_trace", "Leader, one merger", LEADER),
             ("peers_tree_trace", "Peers vote on a plan, tree", LEADER),
             ("hierarchy_ceo_trace", "Leader, managers, workers", LEADER),
             ("27b", "27B single agent", SINGLE),
             ("single_agent_trace", "12B single agent", SINGLE)]
    series = {name: shape8("single_agent_trace", "gemma-3-27b-it") if name == "27b" else shape8(name)
              for name, _, _ in order}
    stats = bootstrap(series)
    marker = {ORACLE: "^", LEADER: "s", SINGLE: "o"}
    order.sort(key=lambda row: stats[row[0]][0])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for y, (key, label, color) in enumerate(order):
        m, lo, hi = stats[key]
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(m, y, marker[color], color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(hi + 0.015, y, f"{m:.2f}", va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(order)), [label for _, label, _ in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy (mean over 240 problems, 95% interval)")
    ax.set_title("One 12B leader over a merge tree beats the 27B; extra planners cost accuracy")
    save(fig, out, "fig6_hierarchies",
         "8-row shape set: 16 stores at 32k and 32 stores at 64k tokens, both question sets, 20 groups. "
         "Every agent is Gemma 3 12B unless named.")


def against_haiku(out):
    """Accuracy against stores with no token budget, beside Haiku 5.5 as one agent."""
    lines = [("haiku", "Haiku 5.5 single agent", INK, "D", (4, 3)),
             ("hierarchy_tree_reconstruct_trace", "12B team, correct plan", ORACLE, "^", None),
             ("tree_mergeable", "12B team, leader's plan", LEADER, "s", None),
             ("single_agent_trace", "12B single agent", SINGLE, "o", None)]
    titles = {"main": "Totals, averages, per-customer totals",
              "merge": "Top customer, above a threshold, distinct count"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)
    for ax, s in zip(axes, SETS):
        for name, label, color, mark, dashes in lines:
            path = Path(str(HAIKU).format(s)) if name == "haiku" else Path(str(NO_BUDGET).format(s)) / f"{name}.jsonl"
            ys = by_width(load(path))
            ax.plot(range(4), ys, color=color, linewidth=2, marker=mark, markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=label,
                    **({"dashes": dashes} if dashes else {}))
        ax.set_xticks(range(4), [str(w) for w in WIDTHS])
        ax.set_xlabel("Stores")
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(titles[s])
    axes[0].set_ylabel("Accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Without a budget, 12B teams come near Haiku; on sums only with the correct plan",
                 x=0.01, ha="left", y=1.13, fontsize=12, fontweight="bold", color=INK)
    save(fig, out, "fig7_against_haiku",
         "Groups 1-10, 30 problems per point. Gemma 3 12B with no token budget; Haiku 5.5 at 32k, "
         "with its 23 filter-blocked problems counted wrong.")


def interventions(out):
    """Paired change in accuracy from each change to the team, both question sets pooled."""
    def no_budget(name):
        return {k: v for s in SETS for k, v in accuracies(Path(str(NO_BUDGET).format(s)) / f"{name}.jsonl", (s,)).items()}

    def leader_32k(model):
        # Both leader systems at 32k, keyed so the two systems on one problem share a cluster.
        out = {}
        for s, d in zip(SETS, ("ledger_trace", "ledger_merge")):
            for name in ("hierarchy_tree_trace", "tree_mergeable"):
                for (w, g, q), v in accuracies(RESULTS / d / model / "b32000" / f"{name}.jsonl").items():
                    out[(s, w, g, (name, q))] = v
        return out

    tree = shape8("hierarchy_tree_trace")
    sections = [
        ("Organisation, vs leader over a merge tree (shape set)", [
            ("Correct plan instead of the leader's", paired(shape8("hierarchy_tree_reconstruct_trace"), tree)),
            ("Merge rules for leader and mergers", paired(shape8("tree_mergeable"), tree)),
            ("Leader told to break up long steps", paired(shape8("tree_steps"), tree)),
            ("Peers vote on the plan", paired(shape8("peers_tree_trace"), tree)),
            ("One merger instead of a tree", paired(shape8("hierarchy_trace"), tree)),
            ("A layer of managers", paired(shape8("hierarchy_ceo_trace"), tree))]),
        ("Bigger leader (32k, all 4-32 stores)", [
            ("27B leader instead of 12B", paired(leader_32k("gemma-3-12b-it_plan-gemma-3-27b-it"),
                                                 leader_32k("gemma-3-12b-it")))]),
        ("Harness v2 switches (no budget, 4-32 stores)", [
            ("Two workers per store and a checker", paired(no_budget("team_v2"), no_budget("team_v2_noR"))),
            ("Leader answers in its own thread", paired(no_budget("team_v2"), no_budget("team_v2_noC"))),
            ("One round of questions to workers", paired(no_budget("team_v2"), no_budget("team_v2_noF"))),
            ("All three together", paired(no_budget("team_v2"), no_budget("tree_mergeable")))])]
    rows, headers = [], []
    for header, items in sections:
        headers.append((len(rows), header))
        rows.append(None)
        rows.extend(items)
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.axvline(0, color=MUTED, linewidth=1)
    ys = list(range(len(rows)))[::-1]
    for y, row in zip(ys, rows):
        if row is None:
            continue
        label, (m, lo, hi) = row
        clear = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=INK2, linewidth=2, solid_capstyle="round")
        ax.plot(m, y, "o", markersize=8, color=INK2, markeredgewidth=2,
                markerfacecolor=INK2 if clear else SURFACE, markeredgecolor=INK2)
        ax.text(hi + 0.015, y, f"{m:+.2f}", va="center", color=INK, fontsize=10.5)
    for i, header in headers:
        ax.text(-0.02, ys[i], header, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, fontweight="bold", color=INK)
    ax.set_yticks([y for y, row in zip(ys, rows) if row], [row[0] for row in rows if row])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.35, 0.3)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in accuracy (paired, 95% interval; filled where it excludes zero)")
    ax.set_title("Only a better plan and a merge tree help; more planners, checks, or a bigger leader do not")
    save(fig, out, "fig8_interventions",
         "All Gemma 3 12B except the 27B leader. Both question sets pooled. Intervals are a paired "
         "cluster bootstrap over (set, stores, group).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    for draw in (headline, width_panels, trace_ablation, where_lost, time_accuracy, hierarchies,
                 against_haiku, interventions):
        draw(args.out)
        print("drew", draw.__name__)


if __name__ == "__main__":
    main()
