"""Checks of the swarm analysis on synthetic runs where lambda is known."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from swarm_analysis import (add_model_seconds, analyse, fit_lambda, latency_fit,
                            plot_accuracy_curves, plot_diagnostic,
                            plot_size_curves, problem_values, quantiles)

SIZES = (2, 4, 8, 16)


def synthetic(lam=0.5, problems=100, solved=0.6, noise=0.05, seed=0):
    """Runs where the swarm at N costs N^(1 - lam) and takes N^-lam times the single agent.

    Both systems solve the same problems, so matched accuracy compares the same problems and
    the quantile ratios are exactly Ord's up to the per-seed noise.
    """
    rng = np.random.default_rng(seed)
    base = np.exp(rng.normal(8, 0.6, problems))
    speed = np.exp(rng.normal(3, 0.3, problems))
    good = rng.random(problems) < solved
    runs = []

    def run(config, n, s, p, tokens, seconds, ideal):
        correct = bool(good[p])
        runs.append({"problem_id": f"p{p}", "config": config, "N": n, "seed": s,
                     "final_answer": [1] if correct else [2 + s], "correct": correct,
                     "total_tokens": tokens, "wall_seconds": seconds, "ideal_time": ideal,
                     "status": "correct" if correct else "wrong_answer"})

    for p in range(problems):
        for s in range(16):
            jitter = math.exp(rng.normal(0, noise))
            run("single", 1, s, p, base[p] * jitter, base[p] / speed[p] * jitter,
                0.3 * base[p] * jitter)
        for n in SIZES:
            for s in range(3):
                jitter = math.exp(rng.normal(0, noise))
                run("swarm", n, s, p, base[p] * n ** (1 - lam) * jitter,
                    base[p] / speed[p] * n ** -lam * jitter, 0.3 * base[p] * n ** -lam * jitter)
    return runs


class RuleChecks(unittest.TestCase):
    def test_majority_and_median(self):
        correct = np.array([[True, True, False], [True, False, False]])
        values = np.array([[10.0, 30.0, 1.0], [5.0, 5.0, 5.0]])
        self.assertEqual(problem_values(correct, values).tolist(), [20.0, math.inf])

    def test_quantile_is_ceil_rank(self):
        values = np.array([4.0, 1.0, 3.0, 2.0, math.inf])
        self.assertEqual(quantiles(values, [0.2, 0.4, 0.8, 1.0]).tolist(), [1.0, 2.0, 4.0, math.inf])

    def test_fit_recovers_exact_power_law(self):
        sizes = np.array([2, 4, 8, 16])
        fit = fit_lambda(sizes, sizes ** 0.7, sizes ** -0.3, intercept=False)
        self.assertAlmostEqual(fit["time"], 0.3)
        self.assertAlmostEqual(fit["cost"], 0.3)
        shifted = fit_lambda(sizes, 2 * sizes ** 0.7, 0.5 * sizes ** -0.3, intercept=True)
        self.assertAlmostEqual(shifted["time"], 0.3)
        self.assertAlmostEqual(shifted["cost"], 0.3)


class LatencyChecks(unittest.TestCase):
    def test_fit_and_critical_path(self):
        # Calls follow 0.5s + 1ms per prompt token + 20ms per output token exactly.
        def call(i, parents, tokens_in, tokens_out):
            return {"call_id": i, "parents": parents, "model": "m", "stop_reason": "stop",
                    "input_tokens": tokens_in, "output_tokens": tokens_out,
                    "seconds": 0.5 + 0.001 * tokens_in + 0.02 * tokens_out}
        # A planner, two workers, and a merger: the slower worker is on the critical path.
        run = {"calls": [call(0, [], 100, 50), call(1, [0], 400, 300), call(2, [0], 400, 100),
                         call(3, [1, 2], 600, 200)]}
        fits = latency_fit([run])
        self.assertAlmostEqual(fits["m"]["first"], 0.5, places=6)
        self.assertAlmostEqual(fits["m"]["per_input"], 0.001, places=6)
        self.assertAlmostEqual(fits["m"]["per_output"], 0.02, places=6)
        add_model_seconds([run], fits)
        path = sum(run["calls"][i]["seconds"] for i in (0, 1, 3))
        self.assertAlmostEqual(run["model_seconds"], path, places=2)


class SyntheticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = analyse(synthetic(), "swarm", list(SIZES), "single", ["single"], boot=300,
                              ensemble_draws=100)

    def test_accuracy_curve_recovers_lambda(self):
        for n in SIZES:
            curve = self.summary["accuracy_curves"]["single"][n]
            self.assertAlmostEqual(curve["levels"][0], 0.20)
            self.assertGreater(curve["levels"][-1], 0.5)
            for m, c in curve["times"].items():
                for key in ("lambda_time", "lambda_cost"):
                    self.assertAlmostEqual(np.nanmedian(c[key]), 0.5, delta=0.05, msg=(n, m, key))
                lo, hi, x = map(np.array, (c["x_lo"], c["x_hi"], c["x"]))
                self.assertTrue((lo <= x * 1.001).all() and (x <= hi * 1.001).all())

    def test_size_fit_recovers_lambda(self):
        for m, by_a in self.summary["sizes"]["single"]["fits"].items():
            for a, fits in by_a.items():
                swarm = fits["swarm"]
                self.assertAlmostEqual(swarm["time"], 0.5, delta=0.05, msg=(m, a))
                self.assertAlmostEqual(swarm["cost"], 0.5, delta=0.05, msg=(m, a))
                self.assertLess(abs(swarm["gap"]), 0.05)

    def test_ensembles_of_identical_runs_have_lambda_zero(self):
        # Every seed of a problem is the same run, so N copies cost N times as much and take
        # as long: lambda is 0 for the vote and for the verifier with or without early stopping.
        runs = [r for r in synthetic(noise=0.0) if r["config"] == "single"]
        for r in runs:
            r["final_answer"] = [1] if r["correct"] else [2]
        swarm = [{**r, "config": "swarm", "N": n} for n in SIZES for r in runs if r["seed"] < 3]
        summary = analyse(runs + swarm, "swarm", list(SIZES), "single", ["single"], boot=50,
                          ensemble_draws=20)
        for m, by_a in summary["sizes"]["single"]["fits"].items():
            for a, fits in by_a.items():
                for rule in ("vote", "verifier_stop", "verifier_full"):
                    self.assertAlmostEqual(fits[rule]["time"], 0.0, delta=1e-9, msg=(rule, m, a))
                    self.assertAlmostEqual(fits[rule]["cost"], 0.0, delta=1e-9, msg=(rule, m, a))

    def test_vote_needs_a_plurality(self):
        # Seeds 0-8 answer right, 9-15 give one shared wrong answer: all 16 vote right, and a
        # single seed is right 9 times in 16.
        runs = []
        for s in range(16):
            ok = s < 9
            runs.append({"problem_id": "p0", "config": "single", "N": 1, "seed": s,
                         "final_answer": [1] if ok else [7], "correct": ok, "total_tokens": 1.0,
                         "wall_seconds": 1.0, "ideal_time": 1.0})
        swarm = [{**r, "config": "swarm", "N": 2} for r in runs if r["seed"] < 3]
        from swarm_analysis import Table, ensemble_runs
        table = Table(runs, "single", 1, ["p0"])
        out = ensemble_runs(table, [1, 16], np.random.default_rng(0), 2000)
        self.assertTrue(np.isfinite(out[16]["vote"]["ideal_time"][0]).all())
        share = np.isfinite(out[1]["vote"]["ideal_time"][0]).mean()
        self.assertAlmostEqual(share, 9 / 16, delta=0.04)
        self.assertTrue(swarm)

    def test_plots_render(self):
        with tempfile.TemporaryDirectory() as out:
            plot_accuracy_curves(self.summary, "single", Path(out))
            plot_size_curves(self.summary, "single", Path(out))
            plot_diagnostic(self.summary, ["single"], Path(out))
            names = sorted(p.name for p in Path(out).iterdir())
        self.assertEqual(len(names), 6)


if __name__ == "__main__":
    unittest.main()
