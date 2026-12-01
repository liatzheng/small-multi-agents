"""Compare a swarm with single agents at matched accuracy, in the plane of cost and time ratios.

    python3 swarm_analysis.py RUNS... --swarm CONFIG --ensemble CONFIG --baselines CONFIG... \
        --out DIR [--plots]

Every run is one JSON line with problem_id, config, N, seed, final_answer, correct,
total_tokens, wall_seconds and ideal_time. A run's tokens or time to solve is its value if it
is correct and infinity if not. A configuration solves a problem when a majority of its seeds
are correct, and its value there is the median over the correct seeds. Q(a) is the a-quantile
of those values over problems, so comparing two configurations' Q(a) fixes accuracy at a.
Ord's model (Swarm Scaling) predicts time ratio N^-lambda and cost ratio N^(1 - lambda).
"""

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

# Every time measure a run may carry (run_swarm.TIME_MEASURES, plus model_seconds added here).
# A comparison uses those every run in it has.
TIME_NAMES = {
    "wall_seconds": "wall clock of the whole run",
    "span_seconds": "first call sent to last reply",
    "round_seconds": "slowest call per round, summed",
    "dag_seconds": "critical path, measured seconds",
    "dag_call_seconds": "critical path, with retries",
    "dag_decode_seconds": "critical path, decoding only",
    "dag_first_token_seconds": "critical path, time to first token only",
    "model_seconds": "critical path, fitted per-model latency",
    "ideal_time": "ideal time: output tokens, slowest per round",
    "dag_output_tokens": "critical path, output tokens",
    "dag_tokens": "critical path, prompt and output tokens",
}
TIMES = tuple(TIME_NAMES)
PLOT_TIMES = ("ideal_time", "dag_seconds", "model_seconds", "wall_seconds")
START, STEP = 0.20, 0.01
TARGETS = (0.3, 0.4, 0.5)
LAMBDAS = (0.25, 0.5, 0.75)
# The single agent's side uses this many of its seeds, the swarm's seed count.
SIDE_SEEDS = 3
SMOOTH = 10
RULES = {"vote": "ensemble, majority vote",
         "verifier_stop": "ensemble, verifier, early stopping",
         "verifier_full": "ensemble, verifier, no early stopping"}


def read_runs(paths):
    runs = []
    for path in paths:
        files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    if "config" in record and "N" in record:
                        runs.append(record)
    return runs


class Table:
    """One configuration's runs as (problem, seed) arrays, with problems in a shared order."""

    def __init__(self, runs, config, n, problems):
        by = defaultdict(dict)
        for r in runs:
            if r["config"] == config and r["N"] == n:
                by[r["problem_id"]][r["seed"]] = r
        missing = [p for p in problems if p not in by]
        if missing:
            raise ValueError(f"{config} N={n}: no runs for {len(missing)} problems, "
                             f"such as {missing[0]}")
        seeds = sorted(set.intersection(*(set(by[p]) for p in problems)))
        if not seeds:
            raise ValueError(f"{config} N={n}: no seed was run on every problem")
        self.config, self.n, self.seeds = config, n, seeds
        grid = [[by[p][s] for s in seeds] for p in problems]
        self.extra_runs = sum(len(by[p]) for p in problems) - len(problems) * len(seeds)
        self.correct = np.array([[bool(r["correct"]) for r in row] for row in grid])
        present = [m for m in TIMES if all(r.get(m) is not None for row in grid for r in row)]
        self.values = {m: np.array([[float(r[m]) for r in row] for row in grid])
                       for m in ("total_tokens", *present)}
        self.capped = np.mean([[r.get("status") == "safety_limit" for r in row] for row in grid])
        # Answers become small ids per problem; truth is the id of any correct run's answer.
        self.answers = np.full(self.correct.shape, -1)
        self.truth = np.full(len(problems), -2)
        for i, row in enumerate(grid):
            ids = {}
            for j, r in enumerate(row):
                if r["final_answer"] is not None:
                    self.answers[i, j] = ids.setdefault(json.dumps(r["final_answer"]), len(ids))
                if r["correct"]:
                    self.truth[i] = self.answers[i, j]


def problem_values(correct, values):
    """Median over correct seeds where most seeds are correct, else infinity; seeds on the last axis."""
    solved = correct.sum(-1) * 2 > correct.shape[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.where(correct, values, np.nan), -1)
    return np.where(solved, median, np.inf)


def quantiles(values, levels):
    """The a-quantile over problems (last axis) at each level a: the ceil(aP)-th smallest value."""
    p = values.shape[-1]
    index = np.clip(np.ceil(np.round(np.asarray(levels) * p, 9)).astype(int) - 1, 0, p - 1)
    return np.sort(values, -1)[..., index]


def ratio(top, bottom):
    with np.errstate(invalid="ignore", divide="ignore"):
        out = top / bottom
    return np.where(np.isfinite(top) & np.isfinite(bottom), out, np.nan)


def subsets(rng, count, problems, seeds, take):
    """count draws of take seeds per problem without replacement, as indices (count, P, take)."""
    return np.argsort(rng.random((count, problems, seeds)), -1)[..., :take]


def pick(array, index):
    """A (P, S) array at seed indices (D, P, k), giving (D, P, k)."""
    return np.take_along_axis(np.broadcast_to(array, (index.shape[0], *array.shape)), index, -1)


def side(table, index=None):
    """Per-problem values for tokens and each time, from seed subsets or from every seed."""
    if index is None:
        return {m: problem_values(table.correct, v)[None] for m, v in table.values.items()}
    correct = pick(table.correct, index)
    return {m: problem_values(correct, pick(v, index)) for m, v in table.values.items()}


class Draws:
    """Random draws shared by every comparison, so all baselines and all N see the same resamples.

    point: single-agent seed subsets for the point estimate. rows and boot: a resample of
    problems and fresh subsets for each bootstrap draw.
    """

    def __init__(self, problems, seeds, boot, seed, take=SIDE_SEEDS):
        rng = np.random.default_rng(seed)
        self.take = take
        self.point = subsets(rng, boot, problems, seeds, take)
        self.rows = rng.integers(0, problems, (boot, problems))
        self.boot = subsets(rng, boot, problems, seeds, take)


class Single:
    """A single-agent baseline's per-problem values under the shared draws."""

    def __init__(self, table, draws):
        if len(table.seeds) < draws.take:
            raise ValueError(f"{table.config}: needs at least {draws.take} seeds")
        self.table = table
        self.point = side(table, draws.point)
        self.boot = {m: np.take_along_axis(v, draws.rows, 1)
                     for m, v in side(table, draws.boot).items()}
        self.accuracy = float(np.isfinite(self.point["total_tokens"]).mean())


def compare(swarm, single, levels, draws):
    """Swarm / single ratios of Q(a) at each level, as a point estimate and bootstrap draws.

    The swarm keeps all its seeds. The single agent's side is a random SIDE_SEEDS of its seeds,
    drawn afresh for each estimate; the point estimate takes the median Q over those draws.
    """
    sw = side(swarm)
    point, boot = {}, {}
    for m in (k for k in sw if k in single.point):
        q_single = np.median(quantiles(single.point[m], levels), 0)
        point[m] = ratio(quantiles(sw[m], levels)[0], q_single)
        boot[m] = ratio(quantiles(sw[m][0][draws.rows], levels),
                        quantiles(single.boot[m], levels))
    return point, boot


def rolling(values, window=SMOOTH):
    """Centred rolling mean over window consecutive levels, shorter at the ends; NaNs skipped."""
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        lo = max(0, i - (window - 1) // 2)
        chunk = values[lo:lo + window]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out


def accuracy_curve(swarm, single, draws):
    """Analysis 1: the ratio point at every level from START to the lower final accuracy."""
    accuracy = float(np.isfinite(side(swarm)["total_tokens"]).mean())
    top = min(accuracy, single.accuracy)
    levels = np.round(np.arange(START, top + 1e-9, STEP), 2)
    out = {"swarm_accuracy": accuracy, "single_accuracy": single.accuracy,
           "levels": levels.tolist(), "times": {}}
    if not len(levels):
        return out
    point, boot = compare(swarm, single, levels, draws)
    log_n = np.log(swarm.n)
    for m in (k for k in point if k != "total_tokens"):
        x, y = point["total_tokens"], point[m]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            band = [np.nanpercentile(boot[k], q, 0) for k in ("total_tokens", m) for q in (5, 95)]
        out["times"][m] = {
            "x": x.tolist(), "y": y.tolist(),
            "x_smooth": np.exp(rolling(np.log(x))).tolist(),
            "y_smooth": np.exp(rolling(np.log(y))).tolist(),
            "x_lo": band[0].tolist(), "x_hi": band[1].tolist(),
            "y_lo": band[2].tolist(), "y_hi": band[3].tolist(),
            "lambda_time": (-np.log(y) / log_n).tolist(),
            "lambda_cost": (1 - np.log(x) / log_n).tolist(),
        }
    return out


def ensemble_runs(source, sizes, rng, count):
    """Simulated independent ensembles of N of the source's seeds per problem, drawn count times.

    Returns {N: {rule: {time: (cost, time)}}}, each array (count, P) with infinity where the
    ensemble fails. vote: the plurality answer, ties broken at random, costs the sum of tokens
    and the slowest draw's time. verifier: correct if any draw is, at the fastest correct draw's
    time; with early stopping it costs N times that draw's tokens, without it the full sum.
    """
    problems, seeds = source.correct.shape
    kinds = max(int(source.answers.max()) + 1, 1)
    out = {}
    for n in sizes:
        index = subsets(rng, count, problems, seeds, n)
        correct = pick(source.correct, index)
        tokens = pick(source.values["total_tokens"], index)
        answers = pick(source.answers, index)
        counts = (answers[..., None] == np.arange(kinds)).sum(2)
        winner = np.argmax(counts + 0.5 * rng.random(counts.shape), -1)
        voted = (counts.max(-1) > 0) & (winner == source.truth)
        total = tokens.sum(-1)
        rules = {rule: {} for rule in RULES}
        for m in (k for k in source.values if k != "total_tokens"):
            times = pick(source.values[m], index)
            rules["vote"][m] = (np.where(voted, total, np.inf), np.where(voted, times.max(-1), np.inf))
            fastest = np.where(correct, times, np.inf)
            best = fastest.argmin(-1)[..., None]
            time = np.take_along_axis(fastest, best, -1)[..., 0]
            solved = np.isfinite(time)
            early = n * np.take_along_axis(tokens, best, -1)[..., 0]
            rules["verifier_stop"][m] = (np.where(solved, early, np.inf), time)
            rules["verifier_full"][m] = (np.where(solved, total, np.inf), time)
        out[n] = rules
    return out


def summarize(samples):
    """Median and 90% interval of a (draws, ...) array, ignoring draws where a quantile is missing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {"median": np.nanmedian(samples, 0).tolist(),
                "lo": np.nanpercentile(samples, 5, 0).tolist(),
                "hi": np.nanpercentile(samples, 95, 0).tolist(),
                "finite": np.isfinite(samples).mean(0).tolist()}


def ensemble_points(ensembles, single_table, rng):
    """Ratio points at TARGETS for every simulated ensemble against one seed of the single agent.

    One ensemble draw is one run per problem, so the single agent's side is one random seed per
    problem, and each draw also resamples problems.
    """
    out = {}
    for n, rules in ensembles.items():
        count, problems = next(iter(rules["vote"].values()))[0].shape
        rows = rng.integers(0, problems, (count, problems))
        one = subsets(rng, count, problems, len(single_table.seeds), 1)
        base = {m: np.take_along_axis(v, rows, 1) for m, v in side(single_table, one).items()}
        q_base = {m: quantiles(v, TARGETS) for m, v in base.items()}
        out[n] = {}
        for rule, by_time in rules.items():
            out[n][rule] = {}
            for m, (cost, time) in by_time.items():
                x = ratio(quantiles(np.take_along_axis(cost, rows, 1), TARGETS),
                          q_base["total_tokens"])
                y = ratio(quantiles(np.take_along_axis(time, rows, 1), TARGETS), q_base[m])
                out[n][rule][m] = {"x": x, "y": y}
    return out


def fit_lambda(sizes, x, y, intercept):
    """lambda from log y = c - lambda log N and log x = c + (1 - lambda) log N.

    Without an intercept c is 0, as Ord's model has it when both sides are the same model;
    a different single agent makes N = 1 a ratio other than 1, so c is fitted.
    """
    sizes, x, y = map(np.asarray, (sizes, x, y))
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if keep.sum() < (2 if intercept else 1) or len(set(sizes[keep])) < (2 if intercept else 1):
        return {"time": None, "cost": None, "gap": None, "points": int(keep.sum())}
    ln = np.log(sizes[keep].astype(float))

    def slope(v):
        if intercept:
            return float(np.polyfit(ln, np.log(v), 1)[0])
        return float((ln * np.log(v)).sum() / (ln * ln).sum())

    lam_time, lam_cost = -slope(y[keep]), 1 - slope(x[keep])
    return {"time": lam_time, "cost": lam_cost, "gap": lam_time - lam_cost,
            "points": int(keep.sum())}


def fit_draws(sizes, xs, ys, intercept):
    """The fit on each draw, (draws, len(sizes)) arrays, summarized as median and 90% interval."""
    fits = [fit_lambda(sizes, x, y, intercept) for x, y in zip(xs, ys)]
    out = {}
    for k in ("time", "cost", "gap"):
        v = np.array([f[k] for f in fits if f[k] is not None])
        out[k] = ({"median": float(np.median(v)), "lo": float(np.percentile(v, 5)),
                   "hi": float(np.percentile(v, 95)), "draws": len(v)} if len(v) else None)
    return out


def size_analysis(swarms, single, ensembles, draws, rng, intercept):
    """Analysis 2: ensembles over N and the measured swarm at its N, at each target accuracy."""
    out = {"ensemble": {}, "swarm": {}, "fits": {}}
    simulated = ensemble_points(ensembles, single.table, rng)
    sizes = sorted(simulated)
    boots, points = {}, {}
    for n, swarm in swarms.items():
        points[n], boots[n] = compare(swarm, single, TARGETS, draws)
    times = [m for m in TIMES if all(m in b for b in boots.values())
             and all(m in simulated[n]["vote"] for n in sizes)]
    for n in swarms:
        point, boot = points[n], boots[n]
        out["swarm"][n] = {m: {"x": point["total_tokens"].tolist(), "y": point[m].tolist(),
                               "x_ci": summarize(boot["total_tokens"]),
                               "y_ci": summarize(boot[m])} for m in times}
    for m in times:
        out["fits"][m] = {}
        for i, a in enumerate(TARGETS):
            fits = {}
            for rule in RULES:
                xs = np.array([simulated[n][rule][m]["x"][:, i] for n in sizes]).T
                ys = np.array([simulated[n][rule][m]["y"][:, i] for n in sizes]).T
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    fits[rule] = {**fit_lambda(sizes, np.nanmedian(xs, 0), np.nanmedian(ys, 0),
                                               intercept),
                                  "draws": fit_draws(sizes, xs, ys, intercept)}
            n_swarm = sorted(swarms)
            xs = np.array([boots[n]["total_tokens"][:, i] for n in n_swarm]).T
            ys = np.array([boots[n][m][:, i] for n in n_swarm]).T
            fits["swarm"] = {**fit_lambda(n_swarm, [out["swarm"][n][m]["x"][i] for n in n_swarm],
                                          [out["swarm"][n][m]["y"][i] for n in n_swarm], intercept),
                             "draws": fit_draws(n_swarm, xs, ys, intercept)}
            out["fits"][m][a] = fits
    for n in sizes:
        out["ensemble"][n] = {rule: {m: {"x": summarize(v[m]["x"]), "y": summarize(v[m]["y"])}
                                     for m in times}
                              for rule, v in simulated[n].items()}
    return out


def time_agreement(curves, sizes, against="ideal_time"):
    """How far each measure's time ratios disagree with ideal time's, worst point first.

    factor is how many times larger or smaller one ratio is than the other at the worst level,
    median_factor the same at the median level of that curve.
    """
    worst = []
    for baseline, by_n in curves.items():
        for n in sizes:
            times = by_n[n]["times"]
            if against not in times:
                continue
            base = np.array(times[against]["y"])
            for m, c in times.items():
                if m == against:
                    continue
                other = np.array(c["y"])
                with np.errstate(invalid="ignore", divide="ignore"):
                    factor = np.exp(np.abs(np.log(other / base)))
                if np.isfinite(factor).any():
                    i = int(np.nanargmax(factor))
                    worst.append({"measure": m, "baseline": baseline, "N": n,
                                  "a": by_n[n]["levels"][i], "ratio": float(other[i]),
                                  "ideal_ratio": float(base[i]), "factor": float(factor[i]),
                                  "median_factor": float(np.nanmedian(factor))})
    return sorted(worst, key=lambda w: -w["factor"])


def latency_fit(runs):
    """Per model, least squares seconds = first + per_input * prompt + per_output * output tokens.

    Fitted on each call's successful attempt. A coefficient that comes out negative is noise
    in a quantity that cannot be negative, so it is set to 0 and the rest refitted.
    """
    rows = defaultdict(list)
    for r in runs:
        for c in r.get("calls") or []:
            if c.get("model") and c.get("seconds") and c.get("stop_reason") in ("stop", "length_limit"):
                rows[c["model"]].append((c["input_tokens"], c["output_tokens"], c["seconds"]))
    fits = {}
    for model, data in rows.items():
        a = np.array(data, float)
        design = np.column_stack([np.ones(len(a)), a[:, 0], a[:, 1]])
        coef = np.linalg.lstsq(design, a[:, 2], rcond=None)[0]
        if (coef < 0).any():
            keep = coef >= 0
            coef = np.zeros(3)
            coef[keep] = np.linalg.lstsq(design[:, keep], a[:, 2], rcond=None)[0]
        residual = a[:, 2] - design @ coef
        r2 = 1 - (residual ** 2).sum() / max(((a[:, 2] - a[:, 2].mean()) ** 2).sum(), 1e-12)
        fits[model] = {"first": float(coef[0]), "per_input": float(coef[1]),
                       "per_output": float(coef[2]), "calls": len(a), "r2": float(r2)}
    return fits


def add_model_seconds(runs, fits):
    """Each run's critical path with every call's latency predicted from its model's fit.

    It needs the calls' dependency graph, which run_swarm.py logs; other runs are left as they
    are. A call that never reached a model (a prompt too long) takes no time.
    """
    from run_swarm import dag_path

    def latency(c):
        f = fits.get(c.get("model"))
        if f is None:
            return 0.0
        return f["first"] + f["per_input"] * c["input_tokens"] + f["per_output"] * c["output_tokens"]

    for r in runs:
        calls = r.get("calls") or []
        if calls and all("parents" in c for c in calls) and all(
                c.get("model") in fits for c in calls if c.get("model")):
            r["model_seconds"] = round(dag_path(calls, latency), 2)


def analyse(runs, swarm, sizes, ensemble, baselines, boot=2000, ensemble_draws=500, seed=0,
            take=SIDE_SEEDS):
    configs = [(swarm, n) for n in sizes] + [(b, 1) for b in baselines] + [(ensemble, 1)]
    sets = [{r["problem_id"] for r in runs if (r["config"], r["N"]) == c} for c in configs]
    problems = sorted(set.intersection(*sets))
    if not problems:
        raise ValueError("no problem has runs in every configuration")
    tables = {c: Table(runs, *c, problems) for c in dict.fromkeys(configs)}
    seeds = {len(tables[(b, 1)].seeds) for b in baselines}
    if len(seeds) != 1:
        raise ValueError(f"baselines have different seed counts: {sorted(seeds)}")
    draws = Draws(len(problems), seeds.pop(), boot, seed, take)
    rng = np.random.default_rng(seed + 1)
    swarms = {n: tables[(swarm, n)] for n in sizes}
    source = tables[(ensemble, 1)]
    ensembles = ensemble_runs(source, range(1, len(source.seeds) + 1), rng, ensemble_draws)
    summary = {"problems": len(problems), "swarm": swarm, "ensemble": ensemble,
               "configs": {}, "accuracy_curves": {}, "sizes": {}}
    for (config, n), t in tables.items():
        name = config if n == 1 and config != swarm else f"{config} N={n}"
        summary["configs"][name] = {
            "seeds": len(t.seeds), "run_accuracy": float(t.correct.mean()),
            "safety_limit_share": float(t.capped), "extra_runs_dropped": t.extra_runs}
    for b in baselines:
        single = Single(tables[(b, 1)], draws)
        summary["configs"][b]["accuracy_3_seed_rule"] = single.accuracy
        summary["accuracy_curves"][b] = {n: accuracy_curve(swarms[n], single, draws) for n in sizes}
        summary["sizes"][b] = size_analysis(swarms, single, ensembles, draws, rng,
                                            intercept=b != ensemble)
    for n in sizes:
        acc = float(np.isfinite(side(swarms[n])["total_tokens"]).mean())
        summary["configs"][f"{swarm} N={n}"]["accuracy_3_seed_rule"] = acc
    summary["times"] = [m for m in TIMES if all(m in t.values for t in tables.values())]
    summary["time_agreement"] = time_agreement(summary["accuracy_curves"], sizes)
    summary["diagnostic"] = diagnostic(tables, swarm, sizes, baselines, draws)
    return summary


def diagnostic(tables, swarm, sizes, baselines, draws):
    """Accuracy against Q_tokens(a) for every configuration, from the same quantile rule."""
    levels = np.round(np.arange(STEP, 1 + 1e-9, STEP), 2)
    out = {}
    for b in baselines:
        q = np.median(quantiles(side(tables[(b, 1)], draws.point)["total_tokens"], levels), 0)
        out[b] = {"levels": levels.tolist(), "tokens": q.tolist()}
    for n in sizes:
        q = quantiles(side(tables[(swarm, n)])["total_tokens"], levels)[0]
        out[f"{swarm} N={n}"] = {"levels": levels.tolist(), "tokens": q.tolist()}
    return out


# Plotting. Black text on white; series slots and the blue ramp from the reference palette.
INK, MUTED, GRID, WHITE = "#0b0b0b", "#898781", "#e1e0d9", "#ffffff"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
# Ordinal blue ramp, steps 250-700: the lightest step still clears 2:1 on white.
RAMP = ("#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
        "#104281", "#0d366b")
LAMBDA_MARKERS = {0.25: "^", 0.5: "o", 0.75: "s"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "Helvetica", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.facecolor": WHITE,
        "figure.facecolor": WHITE, "savefig.facecolor": WHITE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.titlesize": 10, "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 8,
    })
    return plt


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def log_limits(xs, ys, pad=1.35):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    xs, ys = xs[np.isfinite(xs) & (xs > 0)], ys[np.isfinite(ys) & (ys > 0)]
    xs, ys = np.append(xs, 1.0), np.append(ys, 1.0)
    return (xs.min() / pad, xs.max() * pad), (ys.min() / pad, ys.max() * pad)


def reference_rays(ax, xlim, ylim):
    """Lines through (1, 1) where Ord's model puts every N for a fixed lambda."""
    for lam in LAMBDAS:
        slope = -lam / (1 - lam)
        x = np.geomspace(*xlim, 50)
        y = x ** slope
        inside = (y >= ylim[0]) & (y <= ylim[1])
        ax.plot(x, y, color=MUTED, lw=0.7, zorder=1)
        if inside.any():
            # Labelled where the ray leaves the plot on the right or bottom, clear of legends.
            j = np.nonzero(inside)[0][-1]
            ax.annotate(rf"$\lambda$={lam}", (x[j], y[j]), fontsize=7, color=INK, ha="right",
                        va="bottom", xytext=(-2, 3), textcoords="offset points")
    ax.plot([1], [1], marker="+", ms=10, mew=1.5, color=INK, zorder=5)
    ax.annotate("(1, 1)", (1, 1), fontsize=7, xytext=(4, -10), textcoords="offset points")


def band(ax, curve, xlim, ylim, color):
    """The union of each level's 90% box, drawn as one shaded region."""
    gx, gy = np.meshgrid(np.geomspace(*xlim, 400), np.geomspace(*ylim, 400))
    mask = np.zeros(gx.shape, bool)
    for x0, x1, y0, y1 in zip(curve["x_lo"], curve["x_hi"], curve["y_lo"], curve["y_hi"]):
        if np.isfinite([x0, x1, y0, y1]).all():
            mask |= (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
    if mask.any():
        ax.contourf(gx, gy, mask.astype(float), levels=[0.5, 1.5], colors=[color], alpha=0.12,
                    zorder=2)


def plot_accuracy_curves(summary, baseline, out, times=None):
    """Plot 1: for each N, the ratio point as target accuracy rises, one panel per time measure."""
    plt = style()
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Patch

    curves = summary["accuracy_curves"][baseline]
    sizes = sorted(curves, key=int)
    cmap = LinearSegmentedColormap.from_list("a", RAMP)
    top = max([max(c["levels"]) for c in curves.values() if c["levels"]] or [START + STEP])
    norm = Normalize(START, max(top, START + STEP))
    times = times or [m for m in PLOT_TIMES if m in summary["times"]]
    cols = min(2, len(times))
    fig, axes = plt.subplots(-(-len(times) // cols), cols, figsize=(5.6 * cols, 5.2 * -(-len(times) // cols)),
                             squeeze=False)
    axes = list(axes.ravel())
    for ax in axes[len(times):]:
        ax.remove()
    axes = axes[:len(times)]
    for ax, m in zip(axes, times):
        xs, ys = [], []
        for n in sizes:
            c = curves[n]["times"].get(m)
            if c:
                xs += c["x_lo"] + c["x_hi"] + c["x"]
                ys += c["y_lo"] + c["y_hi"] + c["y"]
            xs += [int(n) ** (1 - lam) for lam in LAMBDAS]
            ys += [int(n) ** -lam for lam in LAMBDAS]
        xlim, ylim = log_limits(xs, ys)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        reference_rays(ax, xlim, ylim)
        for n in sizes:
            for lam, marker in LAMBDA_MARKERS.items():
                ax.plot(int(n) ** (1 - lam), int(n) ** -lam, marker=marker, ms=6, mfc=WHITE,
                        mec=MUTED, mew=1, zorder=3)
            ax.annotate(f"{n}", (int(n) ** 0.5, int(n) ** -0.5), fontsize=7, color=MUTED,
                        xytext=(-6, -10), textcoords="offset points", ha="right")
            c = curves[n]["times"].get(m)
            if not c:
                continue
            levels = np.array(curves[n]["levels"])
            band(ax, c, xlim, ylim, INK)
            ax.scatter(c["x"], c["y"], c=levels, cmap=cmap, norm=norm, s=8, alpha=0.45,
                       linewidths=0, zorder=3)
            pts = np.column_stack([c["x_smooth"], c["y_smooth"]])
            ok = np.isfinite(pts).all(1)
            pts, lv = pts[ok], levels[ok]
            if len(pts) > 1:
                segs = np.stack([pts[:-1], pts[1:]], 1)
                lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=2, zorder=4)
                lc.set_array((lv[:-1] + lv[1:]) / 2)
                ax.add_collection(lc)
            if len(pts):
                ax.annotate(f"N={n}", pts[-1], fontsize=8, fontweight="bold",
                            xytext=(5, 0), textcoords="offset points", va="center", zorder=6)
        ax.set_xlabel("cost ratio, swarm / single (tokens)")
        ax.set_ylabel(f"time ratio, swarm / single ({m.replace('_', ' ')})")
        ax.set_title(TIME_NAMES[m])
        handles = [plt.Line2D([], [], ls="", marker=mk, mfc=WHITE, mec=MUTED,
                              label=rf"Ord, $\lambda$={lam} at each N")
                   for lam, mk in LAMBDA_MARKERS.items()]
        handles.append(Patch(color=INK, alpha=0.12, label="90% bootstrap"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes, label="target accuracy a", shrink=0.8)
    fig.suptitle(f"{summary['swarm']} vs {baseline}, at matched accuracy", x=0.02,
                 ha="left", fontsize=11)
    save(fig, out, f"plot1_{slug(baseline)}")
    plt.close(fig)


def plot_size_curves(summary, baseline, out, times=None):
    """Plot 2: simulated ensembles over N and the measured swarm, one panel per (time, a)."""
    plt = style()
    sizes = summary["sizes"][baseline]
    colors = dict(zip(RULES, SLOTS))
    times = times or [m for m in PLOT_TIMES if m in summary["times"]]
    fig, axes = plt.subplots(len(times), len(TARGETS), figsize=(13, 4.25 * len(times)),
                             squeeze=False)
    for row, m in enumerate(times):
        for col, a in enumerate(TARGETS):
            ax = axes[row][col]
            xs, ys = [], []
            ens = {rule: ([sizes["ensemble"][n][rule][m]["x"]["median"][col] for n in sizes["ensemble"]],
                          [sizes["ensemble"][n][rule][m]["y"]["median"][col] for n in sizes["ensemble"]])
                   for rule in RULES if sizes["ensemble"]}
            # Measured points: the swarm, and a measured ensemble when there is no simulated one.
            groups = [(sizes["swarm"], INK, "D", f"{summary['swarm']} (measured)")]
            if sizes.get("measured_ensemble"):
                groups.append((sizes["measured_ensemble"], SLOTS[0], "o",
                               summary.get("measured_ensemble", "ensemble (measured)")))
            for x, y in ens.values():
                xs += x
                ys += y
            for sw, *_ in groups:
                for n in sw:
                    xs += [sw[n][m]["x_ci"]["lo"][col], sw[n][m]["x_ci"]["hi"][col]]
                    ys += [sw[n][m]["y_ci"]["lo"][col], sw[n][m]["y_ci"]["hi"][col]]
            xlim, ylim = log_limits(xs, ys)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            reference_rays(ax, xlim, ylim)
            for rule, (x, y) in ens.items():
                ax.plot(x, y, color=colors[rule], lw=2, marker="o", ms=3,
                        label=f"{RULES[rule]}, N = 1 to {len(x)}", zorder=3)
            for sw, color, marker, name in groups:
                labelled = False
                for k, n in enumerate(sw):
                    x, y = sw[n][m]["x"][col], sw[n][m]["y"][col]
                    if not np.isfinite([x, y]).all():
                        continue
                    xe = [[x - sw[n][m]["x_ci"]["lo"][col]], [sw[n][m]["x_ci"]["hi"][col] - x]]
                    ye = [[y - sw[n][m]["y_ci"]["lo"][col]], [sw[n][m]["y_ci"]["hi"][col] - y]]
                    ax.errorbar([x], [y], xerr=np.clip(np.nan_to_num(xe), 0, None),
                                yerr=np.clip(np.nan_to_num(ye), 0, None), fmt=marker, ms=6,
                                color=color, mfc=color, mec=WHITE, mew=1, elinewidth=1, capsize=2,
                                zorder=5, label=None if labelled else name)
                    labelled = True
                    ax.annotate(f"N={n}" if isinstance(n, int) else str(n), (x, y), fontsize=8,
                                fontweight="bold", xytext=(6, 4 if k % 2 == 0 else -12),
                                textcoords="offset points",
                                zorder=6)
            fit = summary["sizes"][baseline]["fits"][m][a]["swarm"]
            fitted = (rf"; swarm $\lambda_{{time}}$={fit['time']:.2f}, "
                      rf"$\lambda_{{cost}}$={fit['cost']:.2f}" if fit["time"] is not None else "")
            ax.set_title(f"a = {a}, {m.replace('_', ' ')}{fitted}")
            ax.set_xlabel("cost ratio, swarm / single (tokens)")
            ax.set_ylabel("time ratio, swarm / single")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    simulated = f" (simulated ensembles of {summary['ensemble']})" if sizes["ensemble"] else ""
    fig.suptitle(f"Swarm size against {baseline}{simulated}", x=0.02, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, f"plot2_{slug(baseline)}")
    plt.close(fig)


def plot_diagnostic(summary, baselines, out, name="plot3_diagnostic"):
    """Plot 3: accuracy a against Q_tokens(a) for each configuration, the usable range shaded."""
    plt = style()
    diag = summary["diagnostic"]
    swarm_keys = [k for k in diag if k not in baselines]
    groups = (("single agents", list(baselines)),
              (f"{summary['swarm']} by N, with the same-model single agent",
               swarm_keys + [summary["ensemble"]] if summary["ensemble"] in diag else swarm_keys))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (title, keys) in zip(axes, groups):
        # The swarm model's own single agent is black in both panels; the rest take slots in order.
        others = iter(SLOTS)
        for key in keys:
            color = INK if key == summary["ensemble"] else next(others, None)
            if color is None:
                break
            d = diag[key]
            q, lv = np.array(d["tokens"]), np.array(d["levels"])
            ok = np.isfinite(q)
            ax.plot(q[ok], lv[ok], color=color, lw=2, label=key)
        ax.axhline(START, color=MUTED, lw=0.7)
        ax.annotate(f"a = {START:.2f}, where the comparison starts", (1, START), fontsize=7,
                    xycoords=("axes fraction", "data"), xytext=(-4, -10),
                    textcoords="offset points", ha="right")
        ax.set_xscale("log")
        ax.set_xlabel("tokens to solve, Q_tokens(a)")
        ax.set_title(title)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("accuracy a (share of problems solved)")
    fig.suptitle("Usable range of a: a curve stops at its final accuracy", x=0.02, ha="left",
                 fontsize=11)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


def slug(config):
    return config.replace("/", "_").replace(" ", "_")


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def print_report(summary, baselines, sizes):
    print(f"{summary['problems']} problems")
    for name, c in summary["configs"].items():
        print(f"  {name}: {c['seeds']} seeds, run accuracy {c['run_accuracy']:.2f}, "
              f"3-seed-rule accuracy {c.get('accuracy_3_seed_rule', float('nan')):.2f}, "
              f"safety limit {c['safety_limit_share']:.1%}")
    for b in baselines:
        for n in sizes:
            levels = summary["accuracy_curves"][b][n]["levels"]
            span = f"{levels[0]:.2f}-{levels[-1]:.2f}" if levels else "empty"
            print(f"  usable a vs {b}, N={n}: {span}")
    print("  time ratio of each measure against ideal time, worst point per measure:")
    seen = set()
    for w in summary["time_agreement"]:
        if w["measure"] in seen:
            continue
        seen.add(w["measure"])
        flag = "  OVER 2x" if w["factor"] > 2 else ""
        print(f"    {w['measure']}: {w['ratio']:.2f} vs {w['ideal_ratio']:.2f} "
              f"({w['factor']:.2f}x, median {w['median_factor']:.2f}x) at {w['baseline']} "
              f"N={w['N']} a={w['a']}{flag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run JSONL files or directories of them")
    parser.add_argument("--swarm", required=True, help="the swarm's config, run at every --sizes N")
    parser.add_argument("--sizes", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--ensemble", required=True,
                        help="single-agent config whose seeds form the simulated ensembles")
    parser.add_argument("--baselines", nargs="+", required=True, help="single-agent configs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--boot", type=int, default=2000, help="bootstrap resamples of problems")
    parser.add_argument("--ensemble-draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration", nargs="+", type=Path,
                        help="runs made one call at a time, to fit each model's latency for "
                             "model_seconds; without them the analysed runs are used")
    parser.add_argument("--plot-times", nargs="+", choices=TIMES,
                        help=f"time measures to plot (default: those of {', '.join(PLOT_TIMES)} "
                             "every run has)")
    parser.add_argument("--plots", action="store_true",
                        help="draw the figures; check the time agreement printed first")
    args = parser.parse_args()
    runs = read_runs(args.runs)
    fits = latency_fit(read_runs(args.calibration) if args.calibration else runs)
    add_model_seconds(runs, fits)
    summary = analyse(runs, args.swarm, args.sizes, args.ensemble,
                      args.baselines, args.boot, args.ensemble_draws, args.seed)
    summary["latency_fits"] = fits
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(jsonable(summary)))
    for model, f in fits.items():
        print(f"latency {model}: {f['first']:.2f}s + {f['per_input'] * 1000:.3f}s per 1k prompt "
              f"+ {f['per_output'] * 1000:.2f}s per 1k output tokens (r2 {f['r2']:.2f}, "
              f"{f['calls']} calls)")
    print_report(summary, args.baselines, args.sizes)
    if args.plots:
        for b in args.baselines:
            plot_accuracy_curves(summary, b, args.out, args.plot_times)
            plot_size_curves(summary, b, args.out, args.plot_times)
        plot_diagnostic(summary, args.baselines, args.out)
        print(f"Saved figures to {args.out}")


if __name__ == "__main__":
    main()
