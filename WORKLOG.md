# Worklog

## 2026-11-24: change of direction to wide tasks

### Why the old direction stalled

The Qwen3-4B runs on the two-chain task (dev_systems, dev_planner, thinking off, 16k) gave single 0.48, ensemble 0.40, hierarchy 0.25, thinking planner 0.28, and trace planner 0.08. Reading the logs showed four problems with the setup rather than with coordination itself:

- The budget never bound. The single agent used about 3.1k of 16k tokens, so the hypothesis (coordination helps when the work exceeds one agent's budget) predicted no gain, and none appeared.
- Failures were mod-reduction slips. Splitting the work cannot remove arithmetic errors. Repeating it can: the ensemble had a correct attempt on 80-90% of d2 problems, but exact-pair voting lost it.
- The worker prompt in `run_hierarchy.py` asked for "the requested variable and its value in one short line". With thinking off, workers answered without working: worker 2 averaged 75 output tokens (17 with the trace planner). The hierarchy scores mostly measured this.
- The dependent version changes one variable reference in a two-chain problem, which only makes the split pure overhead.

### New design

Make tasks bigger, not computationally harder. Each problem asks for w target chains of depth d among w distractor chains, with easy per-step arithmetic (mod 97, factors up to 5, offsets up to 19). A dependent fraction f links a share of the target chains so that one starts from another's result, which forces workers to wait. Every group keeps the same labels, coefficients and equation order across f, so total work is fixed and only parallelism changes.

Predictions:

- The single agent degrades as w grows.
- The ensemble (B/3 per attempt) starves first, since each attempt must still solve all w chains.
- A hierarchy with one worker per chain needs only one chain's worth of tokens per worker and runs workers in parallel, so it wins on accuracy and time.
- Dependence removes the parallel speedup. This reverses the proposal's direction (the proposal predicted gains grow with interdependence), so Lily should hear about it.

Model: Gemma-3 4B/12B/27B through OpenRouter, using the $200 credit. Qwen3 1.7B/4B/8B are not on OpenRouter (checked 2026-11-24). All calls are pinned to DeepInfra with no fallback: 4B and 12B in bf16, 27B in fp8 (no bf16 endpoint). Sampling follows Gemma's generation config: temperature 1.0, top_k 64, top_p 0.95. Gemma has no thinking mode.

### Code

- `generate_wide.py` generates the problems and stores each target's chain (the oracle plan) in the record. Checked: every answer and oracle plan reproduces from the prompt.
- `run_wide.py` is a standalone OpenRouter runner. The old runners and Lia's notebook are unchanged.
  - Systems:
    - `single_agent`: one call with budget B.
    - `ensemble`: 3 attempts at B/3 each, with a majority vote per target.
    - `hierarchy_oracle`: one worker per chain at B/w, with assignments built by code from the oracle plan. Planning costs no tokens, so this is an upper bound.
    - `hierarchy`: a model planner gets B/4 and writes a JSON list of self-contained assignments. Workers split the rest evenly.
  - Workers see only their assignment, never the full problem. Otherwise input cost grows with w squared.
  - Dependent workers wait for the worker they depend on and receive its reported value. Code merges the values; no model does the merge.
  - Budgets are charged with the provider's token counts. A local Gemma tokenizer sets `max_tokens`, and its count matched DeepInfra's exactly on every call checked.
  - Logged per problem: all-correct, per-target accuracy, total tokens, critical-path output tokens and seconds (the slowest call per parallel round), and rounds.
  - `--planner-model` and `--planner-provider` run the planner on another model. If a planner names a non-requested variable in "after", the link is dropped and counted in `plan_dropped_after`. Before this change such plans failed as `invalid_plan`, which was rejecting plans that were otherwise correct.
- Runs go locally under `caffeinate`. The first calibration run stalled for about 1.5 hours when the Mac slept.

### Calibration: Gemma-3 4B, `results/wide_calibrate/`

Settings: 10 groups at each of w = 2, 4, 8, 16, depth 3, f in {0, 0.5, 1}, so 120 problems per system and budget. Budgets were 8k and 16k. Spend was $0.40.

Share of target variables correct at 8k:

| system | w2 | w4 | w8 | w16 |
|---|---|---|---|---|
| single agent | 0.77 | 0.54 | 0.20 | 0.01 |
| ensemble | 0.87 | 0.26 | 0.00 | 0.00 |
| hierarchy, oracle plan | 1.00 | 0.82 | 0.97 | 0.12 |
| hierarchy, 4B planner | 0.10 | 0.05 | 0.00 | 0.00 |

Share of target variables correct at 16k:

| system | w2 | w4 | w8 | w16 |
|---|---|---|---|---|
| single agent | 0.72 | 0.61 | 0.21 | 0.01 |
| ensemble | 0.88 | 0.50 | 0.12 | 0.00 |
| hierarchy, oracle plan | 0.98 | 0.83 | 0.95 | 0.77 |
| hierarchy, 4B planner | 0.07 | 0.06 | 0.00 | 0.00 |

Tokens per problem at 16k (single / ensemble / oracle):

| | w2 | w4 | w8 | w16 |
|---|---|---|---|---|
| total tokens | 1573 / 4550 / 1024 | 2727 / 8508 / 2009 | 5179 / 13166 / 4167 | 11256 / 15651 / 8724 |
| critical-path output tokens, single vs oracle | 1221 vs 520 | 2100 vs 955 | 4004 vs 1728 | 8745 vs 3051 |

Findings:

- **Single agent:** degrades with width and barely changes between 8k and 16k, so the failures come from task size, not budget. At w16 with 8k, 20 of 30 runs hit the cap.
- **Ensemble:** beats the single agent only at w2. From w4 its attempts run out of tokens: 48 of 90 attempts at 8k, and at w8 89 of 90.
- **Oracle hierarchy:** close to perfect through w8 and uses fewer total tokens than the single agent.
  - At w16 with 8k it starves at 500 tokens per worker (195 of 259 worker calls hit the cap). At 16k it recovers to 0.77.
  - With all 16 chains linked (f = 1) it drops to 0.54, because one slip carries through the rest of the chain.
- **Dependence costs time as predicted.** Oracle at w8, 8k: 6.8s, 26s and 56s for f = 0, 0.5 and 1, with 1, 3.7 and 8 rounds, which equals the critical path.
- **Dependence also lowers accuracy for every system.** The single agent at w4, 8k: 0.70 at f = 0 vs 0.42 at f = 1.
- **The 4B planner cannot decompose the task.**
  - It writes invalid plans, or assignments that hold only the target's last equation, so workers invent missing inputs.
  - At w8 with 8k it runs out of its B/4 share.
  - At w16 with 8k the prompt alone is longer than B/4.

Caveats:

- Each width uses different random problems and there are only 10 groups, so differences around 0.1 are noise. The oracle's w4 score (0.82) being below its w8 score (0.97) comes from slips clustered in groups 3, 6 and 9.
- Wall-clock seconds moved with provider load between runs (single agent at w4: 25s at 8k vs 93s at 16k), so critical-path output tokens is the time metric to report.
- One sample per problem.

### Planner size, first run (discarded): `results/wide_planner/`

Setup: 4B, 12B and 27B planners with 4B workers, on the same 120 problems at 8k and 16k. This tests the proposal's claim that the orchestrator matters more than the workers, with the planner's tokens counted in the budget. Spend was $0.19.

Share of target variables correct at 16k:

| planner | w2 | w4 | w8 | w16 |
|---|---|---|---|---|
| 4B | 0.05 | 0.07 | 0.00 | 0.00 |
| 12B | 0.17 | 0.17 | 0.11 | 0.01 |
| 27B | 0.20 | 0.17 | 0.15 | 0.01 |

These numbers understate the planners because of a harness asymmetry. Oracle assignments end with "Find <target>.", but model-planned assignments did not name the target, so workers often computed the target correctly and then reported an intermediate variable on their last line. Fixed in `hierarchy_steps`: code now appends "Find <target>." to every model-planned assignment.

Other observations from this run:

- At w16, every planner hits its B/4 cap or the prompt alone exceeds it (30 of 30 at 8k).
- Workers with complete 27B-planned assignments (every update on the chain plus its start present) were right 61/123 times on independent chains, before the fix above.
- Incomplete assignments were essentially never right.

### Planner size with the fix: `results/wide_planner_v2/`

Same setup as the first run, with "Find <target>." appended to every assignment. Total OpenRouter spend after this run: $0.82.

Share of target variables correct, 4B workers (single agent and oracle repeated from calibration):

| system | budget | w2 | w4 | w8 | w16 |
|---|---|---|---|---|---|
| single agent 4B | 16k | 0.72 | 0.61 | 0.21 | 0.01 |
| hierarchy, oracle plan | 16k | 0.98 | 0.83 | 0.95 | 0.77 |
| hierarchy, 4B planner | 16k | 0.12 | 0.06 | 0.00 | 0.00 |
| hierarchy, 12B planner | 16k | 0.13 | 0.16 | 0.29 | 0.01 |
| hierarchy, 27B planner | 16k | 0.50 | 0.19 | 0.21 | 0.03 |
| hierarchy, 27B planner | 8k | 0.40 | 0.20 | 0.01 | 0.00 |

Fraction of planner dependency links ("after") that match the true structure:

| planner | w2 | w4 | w8 |
|---|---|---|---|
| 4B | 0.59 | 0.55 | 0.27 |
| 12B | 0.46 | 0.43 | 0.26 |
| 27B | 0.78 | 0.52 | 0.46 |

Worker accuracy by assignment quality (16k, w <= 8, plans that ran). An assignment is complete if every update on the chain and its start appear in it.

| planner | complete, independent | complete, dependent | incomplete |
|---|---|---|---|
| 4B | 14/14 | 0/5 | 1/229 |
| 12B | 84/112 | 11/38 | 1/240 |
| 27B | 87/110 | 13/70 | 3/233 |

Findings:

- **Planning is the bottleneck, not the workers.** Given a complete assignment for an independent chain, 4B workers are right about 75-80% of the time. Given an incomplete one, they are almost never right. Even the 27B planner writes a complete assignment for fewer than half of independent chains.
- **Dependencies are where planners fail most.**
  - Planners match only about half the true links. They often name intermediate variables, which are dropped, or invent links.
  - Dependent chains rarely come out right even when the assignment is complete (13/70 for 27B), because a wrong or missing link means the worker never receives its starting value.
- **A bigger planner helps at small widths.** At w2 the 27B planner scores 0.50 at 16k against 0.12 for the 4B planner.
- **The gain over the single agent appears only for wide independent tasks.** At w8 with f = 0 and 16k: 12B planner 0.55 and 27B planner 0.46, against the single agent's 0.40. With dependence the hierarchy loses. This rests on 10 groups, so it is weak evidence.
- **w16 does not work with any planner.** At 8k the prompt alone exceeds the B/4 planner share. At 16k about half the plans still hit the cap, because rewriting 16 chains of equations is long.

### Single-agent baselines with 12B and 27B: `results/wide_calibrate/gemma-3-12b-it|gemma-3-27b-it/`

Same 120 problems at 8k and 16k. 27B runs in fp8, the only DeepInfra option. Total OpenRouter spend after this run: $1.09.

Share of target variables correct at 16k (4B workers in all hierarchies):

| system | w2 | w4 | w8 | w16 |
|---|---|---|---|---|
| single agent 4B | 0.72 | 0.61 | 0.21 | 0.01 |
| single agent 12B | 0.90 | 0.63 | 0.37 | 0.09 |
| single agent 27B | 0.75 | 0.61 | 0.31 | 0.21 |
| hierarchy, 27B planner | 0.50 | 0.19 | 0.21 | 0.03 |
| hierarchy, oracle plan | 0.98 | 0.83 | 0.95 | 0.77 |

At 8k the bigger single agents are similar: 12B 0.85/0.64/0.42/0.04 and 27B 0.70/0.51/0.25/0.11.

Error analysis: each "vX = ... = N" step the single agent writes, judged against its own previous values. This is a heuristic parse of w4-w16 at 16k.

| model | correct given its input | arithmetic slip | source not yet computed |
|---|---|---|---|
| 4B | 57% | 15% | 28% |
| 12B | 71% | 15% | 13% |
| 27B | 73% | 18% | 10% |

Slip rate by position in the answer (steps 0-9 vs 40+):

| model | steps 0-9 | steps 40+ |
|---|---|---|
| 4B | 0.13 | 0.38 |
| 12B | 0.15 | 0.27 |
| 27B | 0.18 | 0.51 |

Findings:

- **Scale barely helps on wide tasks.** 27B is no better than 12B and only somewhat better than 4B, except at w16.
- **Bigger models trace better but still slip.** "Source not yet computed" falls from 28% to 10% with size, but the mod-reduction slip rate stays around 15-18% for every size and rises the later a step comes in a long answer. The 27B also computes the distractor chains, doubling its work.
- **Decomposition does what scale does not.** 4B workers on oracle assignments make far fewer slips. In a short context they write each reduction out, such as "158 = 1 * 97 + 61". With a perfect split, 4B workers beat the 27B single agent by a wide margin (0.95 vs 0.31 at w8, 0.77 vs 0.21 at w16) while using fewer total tokens.
- **A 27B planner with 4B workers does not reach the 27B single agent.** The gain from splitting depends entirely on plan quality, and no Gemma size plans well enough here.
- **Caveat:** 27B in fp8 may understate it. 12B performing about the same as 27B is worth checking against another provider if this comparison goes in the paper.

## 2026-11-24: second task, ledger aggregation

### Why

On the chain task the split is hidden: assigning equations to workers requires tracing the chains, which is most of the task. Planners therefore fail before workers start. Natalia asked for a task whose split is natural without knowing the answer in advance, so the planner and reconstructor have a fair job.

### Design

- `generate_ledger.py`: k store ledgers, each with n rows of `customer, category, amount`. Amounts are 1-9 and 8 customers are shared across stores. Each group of ledgers gets three questions that differ in how per-store results merge:
  - `total`: add the per-store totals (distributive).
  - `average` of one category, rounded down: needs a total and a count per store (algebraic). Averaging the per-store averages is wrong.
  - `customer_totals`: every customer's total across all stores, 8 targets (group-by across chunks). This scores per target like the chain task, so one slip costs one customer rather than the whole problem.
- `run_ledger.py` reuses the OpenRouter client, budget accounting and timing from `run_wide.py`. It has five systems:
  - `single_agent`: the full budget.
  - `ensemble`: 3 attempts at B/3 each, with a per-target majority vote.
  - `hierarchy_oracle`: code gives each store to its own worker with a correct, fixed instruction, and code merges the reports.
  - `hierarchy_reconstruct`: the same workers, but a model reconstructor merges the reports. It gets B/4 held back, and isolates how hard the merge is.
  - `hierarchy`: a model planner (B/8) sees the question and one example ledger and writes the worker instruction. Workers run in parallel, and the reconstructor answers from the reports alone.
- Every role is told to add a list one number at a time with running totals. Without that, 4B summed 12 numbers in one expression and slipped.

### Smoke tests and fixes (scratchpad, not kept)

- **First version:** 4B, amounts 1-60, a top-customer question. Everything was wrong. Workers summed 12 numbers in one line, and the oracle average instruction was ambiguous.
- **Second version:** a general "running totals" hint. Per-store totals rose to about 78%. However:
  - The answer needs all 16 reports right, so exact match compounded to about 0.78^16.
  - The hint made workers keep one grand total even when told to filter or group.
- **Changes:**
  - Amounts became 1-9.
  - The top-customer question became customer totals.
  - The hint now applies only when adding a list.
  - Single-number answers record `abs_error`.
- **Harness bug, now fixed:** 12B writes one `REPORT:` line per customer, and `extract_report` kept only the last one. It now keeps everything after the first marker. Customer-total reports in the smoke tests before the fix were truncated to one customer, for both code and model merges.

### Worker probe: `results/ledger_worker_probe/`

Each cell is a single-store worker with the correct instruction, 20 workers per cell, re-scored after the report fix:

| model | rows | total | average | customer totals (all right) | per customer |
|---|---|---|---|---|---|
| 4B | 4 | 19/20 | 3/20 | 5/20 | 0.49 |
| 4B | 8 | 17/20 | 0/20 | 1/20 | 0.18 |
| 4B | 12 | 14/20 | 0/20 | 0/20 | 0.16 |
| 12B | 4 | 18/20 | 15/20 | 20/20 | 1.00 |
| 12B | 8 | 20/20 | 17/20 | 17/20 | 0.97 |
| 12B | 12 | 20/20 | 15/20 | 13/20 | 0.93 |

4B cannot filter or group even a 4-row ledger: it keeps a total over every row, or loses track. 12B can, and its remaining average failures are genuine filtering slips. Decision: 12B for every role and 8 rows per store.

### Calibration: Gemma-3 12B, `results/ledger_calibrate/`

10 groups × 4, 8, 16 and 32 stores × 3 questions, at budgets of 8k and 16k, all five systems. 12B handles every role. The run produced 1,200 records with no errors; 15 rate-limit retries all recovered.

Target accuracy at 16k, with 4/8/16/32 stores:

| system | total | average | customer totals |
|---|---|---|---|
| single agent | 0.60/0.30/0.00/0.00 | 0.70/0.50/0.20/0.00 | 0.89/0.61/0.12/0.00 |
| ensemble (B/3) | 0.40/0.30/0.00/0.00 | 0.80/0.50/0.10/0.00 | 0.92/0.61/0.06/0.00 |
| oracle split, code merge | 1.00/0.80/0.70/0.80 | 0.40/0.50/0.60/0.40 | 0.85/0.71/0.66/0.36 |
| oracle split, model merge | 1.00/0.90/0.90/0.30 | 0.30/0.60/0.50/0.50 | 0.87/0.66/0.35/0.07 |
| model planner + model merge | 0.90/0.70/0.70/0.10 | 0.30/0.10/0.20/0.40 | 0.80/0.62/0.30/0.00 |

Critical-path output tokens at 16k (the time proxy), with 4 and 32 stores:

| system | total | average | customer totals |
|---|---|---|---|
| single agent | 383 / 1211 | 310 / 763 | 621 / 2648 |
| oracle split, code merge | 74 / 83 | 197 / 276 | 109 / 143 |
| model planner + model merge | 277 / 677 | 536 / 699 | 958 / 625 |

Findings:

- **On totals, the full model hierarchy beats the single agent at every width.** At 16 stores it scores 0.70 against 0.00, with the planner and the reconstructor both written by the model. Every planner instruction for totals was usable (40/40). The single agent's error grows with width: its median miss is 0 at 4 stores, 12 at 8, 26 at 16 and 67 at 32.
- **Averages show the planning trap.** 17/40 planner instructions asked for the category total without the count, and every one of those 17 scored 0. Plans that asked for both scored 0.43. At small widths the single agent beats the oracle split: workers miss the filter about 15% of the time, and 4 workers compound that.
- **For customer totals, the merge is the bottleneck.** With the oracle split, code merge reaches 0.66 at 16 stores, but model merge only 0.35. The reconstructor has to add 16 reports × 8 customers, which is the same wide aggregation the single agent fails at. My keyword check on planner instructions for this question does not separate good plans from bad ones, so there is no plan-quality number yet.
- **Time:** the oracle split has a nearly constant critical path, 74-83 output tokens for totals at every width. Model hierarchies add the planner and reconstructor in sequence but stay below the single agent at large widths.
- **B/N starvation at 8k with 32 stores:** every hierarchy and the ensemble hit the length limit. Each worker gets 250 tokens, and the prompt uses most of them. At 16k only the average question at 32 stores starves, in `hierarchy_reconstruct` and `hierarchy`. The single agent never starves on this task.
- **Caveat:** 10 groups per cell. Differences around 0.1-0.2 are noise.

### Tree merge: `hierarchy_tree_reconstruct` and `hierarchy_tree`

Mergers each combine up to 4 reports into one report in the same format, one tree level per round, and a final reconstructor answers. The merge budget left after the workers is split evenly over the remaining merge calls. With 4 stores the tree is the same as the flat merge. The flat merge's messages are unchanged, checked against all 120 logged calls.

Target accuracy at 16k, with 4/8/16/32 stores:

| system | total | average | customer totals |
|---|---|---|---|
| oracle split, flat model merge | 1.00/0.90/0.90/0.30 | 0.30/0.60/0.50/0.50 | 0.87/0.66/0.35/0.07 |
| oracle split, tree merge | 1.00/0.70/0.70/0.40 | 0.40/0.60/0.60/0.50 | 0.86/0.72/0.60/0.00 |
| model planner, flat merge | 0.90/0.70/0.70/0.10 | 0.30/0.10/0.20/0.40 | 0.80/0.62/0.30/0.00 |
| model planner, tree merge | 0.80/0.70/0.50/0.10 | 0.30/0.20/0.20/0.00 | 0.75/0.65/0.60/0.00 |

- **The tree fixes the customer-totals merge at 16 stores.** It reaches 0.35 → 0.60 with the oracle split and 0.30 → 0.60 with the model planner, close to the code merge's 0.66.
- **At 32 stores the tree starves.** At 16k, all 80 level-1 mergers in the customer-totals problems hit the length limit. Each gets 610 tokens, its input is about 346, and the remaining 264 are too few to add 4 × 8 numbers stepwise. Splitting the merge budget evenly does not scale with tree size; this is the B/N problem moved up one level.
- **Totals and averages:** no clear change, within the noise of 10 groups.
- An `OSError` ("No route to host") stopped the first attempt after 85 problems. `run_wide.py` now retries on any `OSError`, and the run resumed.

## 2026-11-25 to 11-27: main run, `results/ledger_main/`

The main run uses 30 groups × 4, 8, 16 and 32 stores × 3 questions (seed 7301, 8 rows, 12B for every role), which keeps it separate from the calibration problems. It runs from a queue script (scratchpad `night.sh`) with automatic resume. The queue is 12B at 16k, then 12B at 8k, then the 27B (fp8) single agent and ensemble at both budgets.

Run history:

- An `IncompleteRead` (a response cut off mid-body) failed one step. The queue resumed it, and `run_wide.py` now also retries on `http.client.HTTPException`.
- On 11-25, Claude Code stopped the queue because the Mac ran low on memory, after 16k `single_agent`, `ensemble` and `hierarchy_oracle` and 54/360 of `hierarchy_reconstruct`. Natalia committed the partial results.
- On 11-27 the queue was restarted with `--resume` and skipped finished problems. DeepInfra rate-limited heavily early on (about 3,900 retries), but every call went through.
- The queue finished on 11-27: all 7 systems at both budgets for 12B, and the 27B single agent and ensemble at both budgets.

### 16k, complete

Target accuracy with 4/8/16/32 stores:

| system | total | average | customer totals |
|---|---|---|---|
| single agent | 0.40/0.27/0.00/0.00 | 0.73/0.43/0.03/0.10 | 0.88/0.64/0.12/0.03 |
| ensemble (B/3) | 0.43/0.07/0.00/0.00 | 0.87/0.43/0.00/0.03 | 0.94/0.64/0.15/0.00 |
| oracle split, code merge | 1.00/0.83/0.87/0.70 | 0.53/0.63/0.47/0.33 | 0.88/0.82/0.71/0.41 |
| oracle split, flat model merge | 1.00/0.93/0.87/0.50 | 0.57/0.60/0.43/0.27 | 0.86/0.78/0.34/0.01 |
| oracle split, tree merge | 1.00/0.87/0.77/0.27 | 0.53/0.63/0.50/0.33 | 0.86/0.76/0.62/0.00 |
| model planner, flat merge | 0.73/0.83/0.67/0.23 | 0.37/0.17/0.17/0.10 | 0.90/0.72/0.15/0.00 |
| model planner, tree merge | 0.83/0.80/0.70/0.20 | 0.23/0.27/0.20/0.07 | 0.90/0.70/0.30/0.00 |

Critical-path output tokens with 4/8/16/32 stores:

| system | total | average | customer totals |
|---|---|---|---|
| single agent | 414/532/632/1209 | 366/449/449/772 | 631/902/1631/2835 |
| ensemble | 527/710/672/1234 | 402/551/595/1057 | 754/980/1851/3028 |
| oracle split, code merge | 79/83/87/84 | 175/206/229/260 | 114/122/133/148 |
| oracle split, flat model merge | 196/258/374/511 | 375/550/647/664 | 644/1014/1693/2437 |
| oracle split, tree merge | 203/284/324/406 | 361/598/768/902 | 605/1121/1576/799 |
| model planner, flat merge | 269/366/430/585 | 462/502/606/693 | 1103/1574/1716/349 |
| model planner, tree merge | 269/417/429/542 | 456/576/786/771 | 1071/1658/1799/936 |

The 32-store customer-totals critical tokens for the tree and the model planner are low because merge calls starve and stop early, not because they are fast.

### 8k, complete

Target accuracy with 4/8/16/32 stores:

| system | total | average | customer totals |
|---|---|---|---|
| single agent | 0.30/0.27/0.00/0.00 | 0.73/0.40/0.00/0.03 | 0.91/0.65/0.14/0.00 |
| ensemble (B/3) | 0.30/0.13/0.00/0.00 | 0.80/0.60/0.00/0.03 | 0.91/0.65/0.00/0.00 |
| oracle split, code merge | 1.00/0.90/0.87/0.00 | 0.53/0.60/0.43/0.00 | 0.88/0.82/0.67/0.00 |
| oracle split, flat model merge | 1.00/0.93/0.87/0.00 | 0.57/0.53/0.47/0.00 | 0.86/0.77/0.30/0.00 |
| model planner, flat merge | 0.77/0.77/0.67/0.00 | 0.33/0.17/0.10/0.00 | 0.89/0.55/0.00/0.00 |
| oracle split, tree merge | 1.00/0.87/0.77/0.00 | 0.53/0.63/0.43/0.00 | 0.87/0.75/0.00/0.00 |
| model planner, tree merge | 0.80/0.87/0.53/0.00 | 0.27/0.23/0.13/0.03 | 0.81/0.14/0.00/0.00 |

At 32 stores every split system and the ensemble starve on every problem: each worker gets 250 tokens or fewer, and the prompt uses most of them. The single agent never starves. Below 32 stores, the 8k results match 16k for the flat systems, so their gains do not depend on a large budget until B/N gets too small.

The tree merge starves earlier at 8k. With the oracle split, every 16-store customer-totals problem and 70% of 16-store averages starve. With the model planner, 73% of 8-store customer-totals problems starve (0.14, against 0.70 at 16k). The even split of the merge budget is the bottleneck.

### 27B single agent and ensemble

Gemma 3 27B (deepinfra/fp8) on the same 360 problems, target accuracy with 4/8/16/32 stores, next to the 12B oracle split with code merge:

| system | budget | total | average | customer totals |
|---|---|---|---|---|
| 27B single agent | 16k | 1.00/0.90/0.80/0.17 | 1.00/0.83/0.53/0.57 | 0.91/0.83/0.30/0.02 |
| 27B ensemble (B/3) | 16k | 1.00/0.97/0.93/0.07 | 0.97/0.83/0.60/0.73 | 0.93/0.85/0.30/0.00 |
| 12B oracle split, code merge | 16k | 1.00/0.83/0.87/0.70 | 0.53/0.63/0.47/0.33 | 0.88/0.82/0.71/0.41 |
| 27B single agent | 8k | 1.00/0.93/0.83/0.13 | 0.87/0.70/0.40/0.60 | 0.92/0.82/0.32/0.02 |
| 27B ensemble (B/3) | 8k | 1.00/0.97/0.87/0.00 | 0.97/0.80/0.63/0.00 | 0.92/0.82/0.07/0.00 |
| 12B oracle split, code merge | 8k | 1.00/0.90/0.87/0.00 | 0.53/0.60/0.43/0.00 | 0.88/0.82/0.67/0.00 |

27B critical-path output tokens at 16k:

| system | total | average | customer totals |
|---|---|---|---|
| 27B single agent | 402/454/785/1348 | 312/428/603/991 | 587/936/1734/2669 |
| 27B ensemble | 464/464/837/1883 | 344/496/739/1089 | 629/1053/1987/2890 |

The 27B single agent never starves at either budget. At 8k the 27B ensemble starves on every 32-store problem and on 83% of 16-store customer-totals problems, the same pattern as the 12B ensemble: starvation comes from the split, not the model size.

### Findings from the main run

- **The calibration pattern holds on held-out problems with 30 groups per cell.**
- **Totals:** every split system beats the single agent from 8 stores up. The fully model-run hierarchy (12B planner, workers and reconstructor) scores 0.67 at 16 stores at both budgets, against 0.00 for the single agent.
- **Averages:** the model planner's average scores (0.10-0.37) sit below the oracle split's (0.33-0.63). This matches the calibration finding that planners often leave out the count. At 4 stores the single agent beats every split system, because worker filter slips compound.
- **Customer totals:** the flat model merge is the bottleneck (0.34 against 0.71 with code merging at 16 stores, 16k). The tree merge recovers most of it (0.62), and with the model planner it doubles 0.15 to 0.30.
- **32 stores:** this is the B/N limit at 8k for every split system, and at 16k for the tree merge's level-1 mergers. Only the oracle split with code merge stays strong at 32 stores and 16k (0.70 on totals).
- **Time:** the oracle split's critical path is nearly flat with width (79-87 tokens for totals), while the single agent's grows about 3x from 4 to 32 stores. Model hierarchies add planner and merge rounds but stay below the single agent at 16 and 32 stores.
- **27B against 12B structure:** the 27B single agent closes most of the gap up to 16 stores on totals and beats every 12B hierarchy on averages at every width. The 12B oracle split still wins on the largest tasks at 16k: totals at 32 stores (0.70 against 0.17), customer totals at 16 stores (0.71 against 0.30) and 32 stores (0.41 against 0.02). A bigger model moves the point where splitting pays off from about 8 stores to 16-32; it does not remove it. The critical-path gain holds at every width, and the 27B failures at 32 stores are errors over a long computation, not starvation. The 12B model planner is below the 27B single agent almost everywhere, so planning remains the weak link.

## 2026-11-27: dependence in the ledger task, `results/ledger_depth/`

### Why and design

The ledger task had no interdependence, the proposal's second axis. Natalia chose to add it for preliminary poster results.

- `generate_ledger.py --linked N --depths ...` gives N stores one extra row like `Eli, tools, one tenth of Store 7's total, rounded down`, inserted at a random position. A store's total includes its own linked row, so the links form chains, and the deepest chain is exactly the given depth.
- Every depth reuses the group's ledgers. Depth 0 is the control: the same amounts as depth 1, written as plain numbers, so depth 0 against depth 1 is the cost of a reference row and depth 1 against 8 is the cost of chain depth with the number of linked stores fixed.
- The default generator output is unchanged (checked byte for byte against `results/ledger_main/problems.jsonl`). An independent resolver (scratchpad `check_depth.py`) verified all 540 answers, depths, and store totals.
- `run_ledger.py` runs workers in one round per link level. A linked worker is given its source store's total as read from that store's worker report, so upstream slips carry downstream. The model-planned hierarchies are blocked on linked problems, because the total is read from the oracle report format.
- Problems: seed 7401, 30 groups, 8 stores (4 linked, depths 0/1/2/4) and 16 stores (8 linked, depths 0/1/2/4/8), total and customer-totals questions: 540 problems. Run with 12B at 16k: single agent, ensemble, oracle split with code merge, oracle split with flat model merge.

Smoke-test fix: with the source total stated before the ledger, 12B workers started their running total with it. It now comes after the ledger, with "It is not a row of this ledger; use it only to work out the amount of the row that refers to Store j."

The run took 1.5 hours. One step failed on a malformed OpenRouter response (`JSONDecodeError`) and the queue resumed it.

### Results

Target accuracy by depth (8 stores: 0/1/2/4; 16 stores: 0/1/2/4/8):

| system | 8 stores, total | 8 stores, customer totals | 16 stores, total | 16 stores, customer totals |
|---|---|---|---|---|
| single agent | 0.27/0.07/0.00/0.07 | 0.60/0.26/0.16/0.21 | 0.03/0.00/0.00/0.00/0.00 | 0.13/0.00/0.01/0.02/0.00 |
| ensemble (B/3) | 0.20/0.00/0.03/0.03 | 0.57/0.20/0.18/0.20 | 0.00/0.00/0.00/0.00/0.00 | 0.09/0.00/0.00/0.00/0.00 |
| oracle split, code merge | 0.87/0.20/0.37/0.43 | 0.73/0.45/0.42/0.53 | 0.73/0.10/0.20/0.27/0.27 | 0.58/0.22/0.28/0.24/0.26 |
| oracle split, flat model merge | 0.83/0.33/0.33/0.37 | 0.60/0.47/0.41/0.51 | 0.77/0.17/0.13/0.30/0.27 | 0.28/0.15/0.15/0.15/0.13 |

Critical-path output tokens by depth:

| system | 8 stores, total | 8 stores, customer totals | 16 stores, total | 16 stores, customer totals |
|---|---|---|---|---|
| single agent | 512/892/985/1012 | 932/1595/1577/1767 | 642/1144/1111/1281/1467 | 1848/1940/1936/2033/1926 |
| ensemble | 691/1024/1086/1248 | 1137/1923/1929/2111 | 650/1400/1382/1658/1991 | 2109/2218/2494/2367/2482 |
| oracle split, code merge | 92/233/332/560 | 137/344/453/743 | 93/290/428/620/1048 | 132/346/538/798/1400 |
| oracle split, flat model merge | 281/416/516/750 | 1115/1251/1398/1747 | 356/572/681/857/1289 | 1554/1946/2033/2206/2811 |

Rounds are depth + 1 for the oracle split and depth + 2 with the model merge. Almost nothing starved: up to 10% of ensemble problems and 3% of model-merge problems on 16-store customer totals.

Linked-worker diagnosis (oracle split, totals, 1,320 linked workers): given the total they were passed, 81% report the right store total, against 98% of unlinked workers. The rate does not depend on depth (0.72-0.85 per cell). It does depend on where the row sits: 0.78 in the middle of the ledger, 0.92-0.93 as the first or last row. The errors are small: a skipped row (45), rounding up instead of down (28), and off-by-a-few slips; only one worker added the full total.

### Findings

- **A reference row costs much more accuracy than chain depth.** Every system drops sharply from depth 0 to depth 1, with the same amounts and the same number of rounds for the baselines. From depth 1 to 8, accuracy is flat or rises slightly within noise. "One tenth, rounded down" mostly absorbs upstream slips, so errors do not compound along the chain.
- **The hierarchy keeps its accuracy lead under dependence.** At every depth the oracle split beats the single agent, for example 16-store totals 0.27 against 0.00 at depth 8, and 8-store customer totals 0.53 against 0.21 at depth 4.
- **The time gain shrinks linearly with depth, as predicted.** The oracle split's critical path grows from 93 to 1048 tokens on 16-store totals as depth goes 0 to 8, while the single agent's grows from 642 to 1467, mostly at the step from depth 0 to 1. At depth 8 the oracle split's advantage is about 1.4x on totals and on customer totals; with a model merge it nearly disappears on totals (1289 against 1467) and reverses on customer totals (2811 against 1926).
- So dependence costs the hierarchy time, not accuracy, in this task. The accuracy cost of dependence comes from the harder rows, and it hits every system.

## 2026-11-27 to 11-28: dependence follow-ups, `results/ledger_depth_full/` and new systems

### Design

- **Compounding links.** `generate_ledger.py --link-amount full` writes the linked row as `the same as Store j's total`, so an upstream slip carries all the way down a chain. Same seed, ledgers, and links as `results/ledger_depth/problems.jsonl` (the tenth set still regenerates byte for byte). Linked store totals reach about 360 at depth 8. The independent resolver verified all 540 problems.
- **`hierarchy_schedule`.** A planner reads every ledger (the full problem prompt) and writes the worker instruction plus lines `Store a needs Store b`. Code drops pairs that would close a cycle and runs workers in that order. The planner gets B/4, because its prompt alone is over B/8 at 16 stores.
- **`hierarchy_discover`.** The planner sees one ledger, as in `hierarchy`. All workers start at once; a worker missing a total writes `NEED: Store j` and is rerun once j has reported.
- Both: every report must include `store total = <n>` (the one line not left to the planner), a flat model reconstructor merges, and each worker round splits the budget left after the reconstructor's share over the stores still without a report. Both log `link_recall` and `link_precision` against the true links.
- Fake-model tests pass for both systems on both problem sets (3,240 runs), and the older tests still pass.
- Queue: full set with all 6 systems at 16k, then the two new systems on the tenth set at 16k, then both at 32k on both sets. The last step hung on dead connections from 02:46 to 12:00 on 11-28; killing the process let the queue resume it.

### Results

Compounding shows in error size, not in exact accuracy: a total is already wrong after one slip, so carrying the slip further only makes it more wrong. Median absolute error on 16-store totals, depths 0/1/2/4/8:

| system | tenth links | full links |
|---|---|---|
| single agent | 26/46/42/39/44 | 56/70/96/298/930 |
| oracle split, code merge | 0/2/2/3/3 | 0/6/18/8/43 |

Customer totals, scored per customer, do show compounding in accuracy: the oracle split's 16-store scores at depths 1-8 fall from 0.22-0.28 (tenth) to 0.15-0.23 (full).

Target accuracy at 16k, depths as before (8 stores: 0/1/2/4; 16 stores: 0/1/2/4/8):

| system | links | 8 stores, total | 8 stores, customer totals | 16 stores, total | 16 stores, customer totals |
|---|---|---|---|---|---|
| single agent | full | 0.23/0.07/0.00/0.00 | 0.57/0.17/0.21/0.16 | 0.00/0.00/0.00/0.00/0.00 | 0.09/0.00/0.02/0.00/0.00 |
| oracle split, code merge | full | 0.87/0.30/0.43/0.57 | 0.72/0.49/0.40/0.47 | 0.70/0.20/0.13/0.30/0.17 | 0.57/0.23/0.15/0.16/0.15 |
| oracle split, model merge | full | 0.87/0.43/0.43/0.60 | 0.63/0.43/0.38/0.40 | 0.70/0.20/0.13/0.37/0.23 | 0.24/0.10/0.05/0.07/0.08 |
| schedule | tenth | 0.73/0.27/0.10/0.00 | 0.38/0.10/0.21/0.22 | 0.33/0.00/0.03/0.03/0.03 | 0.11/0.02/0.02/0.00/0.01 |
| schedule | full | 0.50/0.17/0.30/0.10 | 0.26/0.03/0.10/0.05 | 0.43/0.10/0.00/0.07/0.00 | 0.07/0.00/0.02/0.00/0.01 |
| discover | tenth | 0.73/0.13/0.03/0.03 | 0.54/0.20/0.27/0.22 | 0.40/0.03/0.00/0.00/0.00 | 0.13/0.00/0.00/0.03/0.01 |
| discover | full | 0.47/0.00/0.03/0.00 | 0.50/0.22/0.22/0.22 | 0.33/0.00/0.00/0.00/0.00 | 0.14/0.02/0.02/0.00/0.02 |

At 32k the two new systems change little: on 16-store linked problems they stay at 0.00-0.07 on both sets. The ensemble on the full set matches its tenth-set pattern (near 0 at 16 stores).

Link finding (16k; 32k is the same within a few points):

- Schedule: recall 0.85-1.00, precision 0.83-0.99. At depth 0, where there are no links, the planner still lists dependencies in 86/120 (tenth) and 102/120 (full) problems; these only add rounds.
- Discover: recall 0.56-0.82, precision 0.97-1.00. Workers that do not ask guess the amount.
- With schedule, problems where every link was found score 0.10 (tenth) and 0.10 (full), against 0.03 and 0.01 when some link was missed. Finding the links is not the main loss.

Starvation: discover at 16k starves on 67-93% of 16-store customer-totals problems at depths 1-8 (each rerun re-reads its ledger and instruction, about 600 input tokens, and round 1 uses most of the worker budget). At 32k this falls to 0-10% with almost no gain in accuracy. Schedule starves on 37-40% of 16-store depth-0 customer-totals problems at 16k, from long planner outputs.

Critical-path output tokens: discover is the fastest model-run system (16-store totals at depth 8: 891-1026, against 1406-1467 for the single agent). Schedule is slower even at depth 0, where it averages 7.4 rounds against discover's 3: the dependencies it invents make workers wait. Its planner output is short (median about 140 tokens).

### Findings

- **Dependence costs the oracle split time; with compounding links it also costs accuracy, but far less than it costs the single agent.** The single agent's error grows about 17x with depth on full links; the oracle split's stays small.
- **A 12B planner can find the dependency structure but not write a good plan.** Schedule finds nearly every link, yet scores well below the oracle split even with every link found, and even at depth 0 (16-store totals: 0.33-0.43 against 0.70-0.73). The loss is in its worker instructions and the model merge, as with `hierarchy` in the main run.
- **Worker-side discovery is cheap in time but misses links.** Workers ask for 56-82% of what they need and guess the rest, which makes linked problems nearly always wrong.
- **Budget is not the limit for either model-run system.** Doubling it to 32k removes starvation but not the accuracy gap.

### Next tests, in priority order

1. A merge budget proportional to each call's work (values to add), to test whether the 32-store tree collapse is a budgeting artifact.
2. A better leader: a 27B planner and reconstructor with 12B workers, to see whether a bigger lead fixes the plan and the merge (including the schedule system), compared with the 27B single agent at similar cost. Run 11-28, below.
3. A deeper hierarchy: one leader, a level of managers who each plan and merge for a group of stores, and workers below them. Run 11-28, below.
4. A question where merging needs everything (median sale, distinct customers), where the prediction is that the hierarchy loses. This bounds the claim.
5. Another model family at similar sizes, once the design is settled.
6. Bootstrap confidence intervals on the 30-group cells.

## 2026-11-28: better leader and a CEO-manager-worker hierarchy, `results/ledger_lead/`

### Design

- **Per-job models.** `run_ledger.py --plan-model/--merge-model/--manager-model` (with matching `--*-provider`) route the planner, merger (reconstructor), and manager calls to another model; workers stay on `--model`. The output directory names the jobs, e.g. `gemma-3-12b-it_merge-gemma-3-27b-it_plan-gemma-3-27b-it`. The 27B is `deepinfra/fp8`, the 12B `deepinfra/bf16`.
- **`hierarchy_ceo`.** A CEO sees one ledger and the question and writes an instruction for managers. Each manager gets a group of 4 stores, rewrites the CEO's instruction for its workers, and merges their reports; the CEO merges the managers' reports. Budget: CEO plan B/8, CEO merge B/8, the rest split evenly over groups; within a group the manager's plan gets a quarter of its share and workers split what the plan leaves minus the manager's merge share. Five rounds: CEO plan, manager plans, workers, manager merges, CEO merge.
- Main problem set (`results/ledger_main/problems.jsonl`, 360 problems: 30 groups x 3 questions x 4/8/16/32 stores), 12B workers. Leaders: 12B everywhere; 27B planner and merger; 27B planner only; 27B merger only. 32k and 16k. The 12B baselines at 32k were rerun here so every budget has a 12B reference.
- Then `hierarchy_schedule` with a 27B planner and merger on the tenth-link dependence set (`results/ledger_lead_depth/`, 16k).
- 12:26 to 16:19 on 11-28, no failures besides transient 429s.

### Results

Target accuracy, 4/8/16/32 stores. All rows 32k unless marked; the 27B single agent is 16k, from the main run.

| system | total | average | customer totals | mean |
|---|---|---|---|---|
| 12B hierarchy | 0.73/0.80/0.63/0.20 | 0.27/0.17/0.17/0.03 | 0.88/0.67/0.25/0.04 | 0.40 |
| 27B planner + merger | 0.17/0.10/0.00/0.00 | 0.47/0.33/0.57/0.60 | 0.88/0.55/0.29/0.02 | 0.33 |
| 27B planner only | 0.23/0.17/0.07/0.03 | 0.50/0.50/0.33/0.33 | 0.86/0.70/0.28/0.10 | 0.34 |
| 27B merger only | 0.87/0.80/0.53/0.23 | 0.33/0.23/0.33/0.20 | 0.85/0.70/0.39/0.03 | 0.46 |
| oracle split, 12B model merge | 1.00/0.93/0.87/0.50 | 0.57/0.50/0.47/0.30 | 0.87/0.78/0.35/0.02 | 0.60 |
| oracle split, 27B model merge | 1.00/0.93/0.73/0.60 | 0.57/0.50/0.43/0.47 | 0.85/0.79/0.43/0.07 | 0.61 |
| oracle split, code merge | 1.00/0.90/0.87/0.60 | 0.53/0.60/0.43/0.37 | 0.88/0.84/0.69/0.40 | 0.68 |
| 12B CEO | 0.53/0.33/0.07/0.00 | 0.43/0.40/0.37/0.17 | 0.34/0.63/0.28/0.00 | 0.30 |
| 27B CEO + merger, 12B managers | 0.40/0.33/0.20/0.00 | 0.47/0.50/0.53/0.03 | 0.26/0.63/0.33/0.00 | 0.31 |
| 27B single agent, 16k | 1.00/0.90/0.80/0.17 | 1.00/0.83/0.53/0.57 | 0.91/0.83/0.30/0.02 | 0.66 |

At 16k the pattern is the same (means: 12B hierarchy 0.42 in the main run, 27B planner + merger 0.30, planner only 0.30, merger only 0.44, oracle split with 27B model merge 0.63, 12B CEO 0.23, 27B CEO 0.20). Doubling the budget from 16k to 32k changes neither the 12B hierarchy nor the oracle split by more than noise.

Why the 27B planner breaks totals (32k, total questions):

- Workers get their store total right 57% of the time, against 94% under the 12B planner. With every worker right, the merge is right (8/8 for the 27B merger, 70/72 for the 12B).
- The 27B instructions are long (median about 1,000 characters), 83/120 ask for fields the question does not need (category counts on a total question), 112/120 include a worked example, and 56/120 forbid any text besides the report.
- Workers obeying "no other text" often skip the running total: wrong 77% of the time without step-by-step adding, 28% with it.
- Some also drop the `REPORT:` marker the worker protocol requires, so the merger sees `(no report)`. On 11/120 total problems this happened to every worker and the merger answered 0. This is the planner's instruction overriding the fixed protocol, not a parser bug, and it is counted as a leader failure.
- The same thoroughness helps averages: the 27B plan asks workers for counts, which the average needs and the 12B plan often omits (16 stores: 0.53-0.57 against 0.17).

The CEO system loses accuracy even at 4 stores, where there is a single manager group (customer totals 0.26-0.34 against 0.88 flat). In the problems inspected, the instruction rewritten twice (CEO, then manager) asks for a customer table but no longer tells workers to keep a separate running total per customer, and workers misattribute amounts. Not quantified beyond that.

Schedule with a 27B planner and merger on the tenth set (16k), depths 0/1/2/4/8: accuracy 0.35/0.07/0.08/0.09/0.05 against 0.39/0.10/0.09/0.06/0.02 for 12B. Link recall rises to 0.95-0.99 (12B: 0.88-0.96), precision 0.97-1.00. At depth 0 it invents more dependencies than 12B (12.2 rounds against 7.4).

### Findings

- **A bigger leader does not fix the hierarchy.** The best 27B-led variant (merger only) gains 0.06 mean accuracy over the 12B hierarchy; a 27B planner loses 0.06-0.07. All stay far below the oracle split, so the gap is in the instructions, and a stronger model writes instructions the 12B workers follow worse.
- **The planner's failure mode changes with size.** The 12B planner under-specifies (averages without counts); the 27B planner over-specifies (extra fields, examples, "no other text") and breaks the worker protocol. What the workers need is short, specific, show-your-work instructions, which is what the oracle instruction is.
- **A 27B merger helps where merging is the limit.** On oracle-split reports at 32 stores it lifts totals from 0.50 to 0.60 (equal to code merge) and averages from 0.30 to 0.47 (above code merge). It does not fix customer totals at 16-32 stores (0.43/0.07 against code merge's 0.69/0.40).
- **An extra management layer costs accuracy.** The CEO system is below the flat hierarchy on totals and customer totals at every width, with either leader. Each rewrite of the instruction is another chance to lose the part that matters.
- **Finding dependencies better does not help.** The 27B schedule planner finds more links but accuracy on linked problems stays at 0.05-0.09.

### Follow-up: brief planner and pass-through tree, 32k

- **`hierarchy_brief`** is `hierarchy` with one sentence added to the planner prompt: keep the instruction to a few sentences, ask only for the numbers the reconstructor needs, and do not tell workers to leave out their working or drop the `REPORT:` line. It tests whether the 27B planner's problem is prompt style.
- **Pass-through CEO.** `hierarchy_tree` already is a CEO whose managers only merge: one planner writes the worker instruction and groups of 4 reports are merged without rewriting. At 16 stores it has the CEO's exact shape (4 group merges, then the final merge). At 16k, from the main run: tree 0.43 mean, flat 0.42, CEO 0.23; 16-store totals 0.70 / 0.67 / 0.00. So it was rerun at 32k with both leaders rather than adding a new system.
- 16:32 to 17:47 on 11-28, no failures.

Target accuracy, 4/8/16/32 stores, 32k, 12B workers. "Instr" is the median instruction length in characters, "fmt" the share of worker calls with no `REPORT:` line.

| leader | system | mean | total | average | customer totals | instr | fmt |
|---|---|---|---|---|---|---|---|
| 12B | flat | 0.40 | 0.73/0.80/0.63/0.20 | 0.27/0.17/0.17/0.03 | 0.88/0.67/0.25/0.04 | 538 | 0.014 |
| 12B | brief | 0.43 | 1.00/0.73/0.77/0.37 | 0.30/0.10/0.20/0.03 | 0.83/0.50/0.26/0.05 | 153 | 0.001 |
| 12B | tree | 0.49 | 0.80/0.77/0.60/0.30 | 0.30/0.23/0.27/0.17 | 0.88/0.76/0.56/0.23 | 555 | 0.011 |
| 12B | CEO | 0.30 | 0.53/0.33/0.07/0.00 | 0.43/0.40/0.37/0.17 | 0.34/0.63/0.28/0.00 | 1280 | 0.056 |
| 27B | flat | 0.33 | 0.17/0.10/0.00/0.00 | 0.47/0.33/0.57/0.60 | 0.88/0.55/0.29/0.02 | 930 | 0.104 |
| 27B | brief | 0.38 | 0.57/0.20/0.20/0.10 | 0.47/0.63/0.47/0.23 | 0.82/0.58/0.24/0.02 | 215 | 0.003 |
| 27B | tree | 0.39 | 0.20/0.10/0.10/0.00 | 0.57/0.43/0.57/0.60 | 0.81/0.71/0.48/0.16 | 925 | 0.120 |
| 27B | CEO (12B managers) | 0.31 | 0.40/0.33/0.20/0.00 | 0.47/0.50/0.53/0.03 | 0.26/0.63/0.33/0.00 | 1456 | 0.101 |
| none | oracle split, code merge | 0.68 | 1.00/0.90/0.87/0.60 | 0.53/0.60/0.43/0.37 | 0.88/0.84/0.69/0.40 | | 0.001 |

- The brief prompt does what it says: instructions are 3-4x shorter and the `REPORT:` loss is gone. It lifts totals for both leaders (12B 32 stores 0.20 to 0.37; 27B 4 stores 0.17 to 0.57), but the 27B still asks for numbers the question does not need in 28/120 total instructions (row counts, unique customers) and sometimes reads a total question as per-customer totals. With every worker right, the 27B merger was right 27/27 times. The 27B's 32-store averages fall from 0.60 to 0.23. In a few instructions I read, the counts the average needs are missing; this was not counted.
- The tree is the best planned system so far (12B, 0.49). Its gain over flat is in customer totals and averages, where each merger combines 4 reports instead of 16-32. The 12B tree went from 0.43 at 16k to 0.49 at 32k, unlike flat, so the tree's mergers were budget-limited at 16k (consistent with test 1 of the dependence follow-ups' list).
- Tree against CEO: 0.49 / 0.30 (12B) and 0.39 / 0.31 (27B). The extra merge level is not the cost; the managers' rewrite is. One exception: with a 27B leader the CEO beats the tree on totals (4 stores 0.40 against 0.20), because the 12B managers rewrite the 27B's bad total instruction into one workers can follow.

### Findings from the follow-up

- **Prompt style is part of the 27B planner's problem, not all of it.** A brief prompt removes the protocol breakage but the 27B still decides badly what workers should compute. It stays below the 12B planner (0.38 against 0.43 with the same prompt).
- **Structure helps more than leader size.** A 12B tree beats every 27B-led variant and the 12B flat hierarchy, It still trails the oracle split by 0.19 mean. The gap is smallest on customer totals (16 stores 0.56 against 0.69) and largest on averages (0.16-0.37 lower at every width), where the plan, not the merge, is the limit.
- **Every rewrite of the instruction is a chance to lose it.** The CEO loses to the tree with either leader; only a bad leader instruction is improved by rewriting.

### Next tests

1. Brief planner in a tree (`hierarchy_tree` with `BRIEF_PLAN_PROMPT`): the two fixes target different losses (plan vs merge), so they may add.
2. Merge budget proportional to each merge call's work, now that the tree shows budget limits at 16k.
3. The remaining items from the dependence follow-ups' list (merge-needs-everything question, another model family, confidence intervals).

### Brief planner in a tree, and the merge budget

`hierarchy_brief_tree` is `hierarchy_tree` with `BRIEF_PLAN_PROMPT`. 19:24 to 20:14 on 11-28, no failures.

| leader | budget | mean | total | average | customer totals | instr | fmt |
|---|---|---|---|---|---|---|---|
| 12B | 32k | 0.44 | 1.00/0.73/0.60/0.30 | 0.23/0.07/0.07/0.17 | 0.81/0.66/0.46/0.20 | 147 | 0.004 |
| 12B | 16k | 0.44 | 1.00/0.83/0.63/0.27 | 0.23/0.17/0.20/0.13 | 0.74/0.58/0.49/0.00 | 147 | 0.023 |
| 27B | 32k | 0.40 | 0.60/0.23/0.20/0.07 | 0.40/0.37/0.40/0.40 | 0.80/0.62/0.47/0.20 | 218 | 0.007 |

The fixes do not add. Brief plus tree (0.44) is below the plain 12B tree (0.49). The brief prompt keeps its gain on totals and its loss on averages; the tree's gain on averages is gone.

Test 2 (proportional merge budget) was not run. At 16k with 32 stores the tree's workers alone need about 11.2k and its merges about 5k, more than the budget, so the shortfall is a worker floor, not how the merge share is split. At 32k nothing is starved and 32-store accuracy is still low.

## 2026-11-28: structured messages, a pilot worker, and leaderless peers, `results/ledger_protocol/`

### Why and design

The prose hierarchies lose in the planner's instruction and in the model merge. These systems change how agents communicate instead of adding levels.

- **`hierarchy_schema`.** The planner sees one ledger and returns JSON: a list of fields (name; kind `number` or `per_customer`; combine `sum`/`min`/`max`; a compute instruction) and an answer formula over the field names using only `+ - * /` and parentheses. Code validates the protocol (only those AST nodes, names must be fields), builds the worker instruction with the exact JSON shape to report, combines worker reports, applies the formula (per customer for customer totals), and rounds down. Workers show their working, then `REPORT:` and the JSON. Planner B/8, workers split the rest; no merge call. Statuses: `invalid_plan` (protocol fails validation), `bad_report` (a worker's JSON is missing or lacks a field).
- **`peers_schema`.** No leader. Three peers each see one ledger (stores 1-3) and propose a protocol (B/16 each). If more than one is valid, each peer votes on the list (B/16 each), with the list rotated per voter because the first-listed protocol won 22/24 smoke votes otherwise. Plurality wins, ties to the earliest. Then workers and code merge as above.
- **`hierarchy_pilot` / `hierarchy_pilot_tree`.** The planner writes a prose instruction (B/8), one pilot worker runs it on store 1, and the planner sees the pilot's working and report and revises the instruction (B/8). Then workers and the flat or tree model merge.
- Main problem set, 12B workers. 12B leaders at 32k and 16k; schema and peers with a 27B planner (proposers and voters for peers) at 32k; pilot tree with a 27B planner and merger at 32k.
- 20:15 to 22:57 on 11-28, no failures.

### Results

Target accuracy, 4/8/16/32 stores. "Crit" is the median critical-path output tokens.

| system | leader | budget | mean | total | average | customer totals | crit |
|---|---|---|---|---|---|---|---|
| schema | 12B | 32k | 0.59 | 0.87/0.63/0.43/0.07 | 0.73/0.73/0.60/0.67 | 0.92/0.74/0.53/0.13 | 388 |
| schema | 12B | 16k | 0.48 | 0.80/0.67/0.40/0.10 | 0.57/0.60/0.57/0.00 | 0.89/0.71/0.44/0.00 | 335 |
| schema | 27B | 32k | 0.51 | 0.77/0.70/0.43/0.07 | 0.60/0.53/0.60/0.67 | 0.67/0.66/0.43/0.03 | 469 |
| peers | 12B | 32k | 0.55 | 0.83/0.77/0.53/0.07 | 0.57/0.50/0.33/0.57 | 0.86/0.87/0.69/0.00 | 1101 |
| peers | 12B | 16k | 0.42 | 0.80/0.60/0.50/0.00 | 0.57/0.40/0.40/0.00 | 0.91/0.84/0.05/0.00 | 866 |
| peers | 27B | 32k | 0.61 | 0.93/0.67/0.37/0.20 | 0.67/0.70/0.87/0.90 | 0.87/0.75/0.47/0.00 | 1053 |
| pilot, flat | 12B | 32k | 0.46 | 0.93/0.77/0.60/0.30 | 0.30/0.13/0.20/0.17 | 0.88/0.70/0.47/0.06 | 770 |
| pilot, tree | 12B | 32k | 0.44 | 0.97/0.53/0.43/0.40 | 0.40/0.23/0.20/0.10 | 0.90/0.70/0.38/0.09 | 836 |
| pilot, tree | 27B + 27B merger | 32k | 0.38 | 0.17/0.10/0.03/0.00 | 0.40/0.47/0.67/0.63 | 0.82/0.67/0.56/0.10 | 1306 |
| tree (prose) | 12B | 32k | 0.49 | 0.80/0.77/0.60/0.30 | 0.30/0.23/0.27/0.17 | 0.88/0.76/0.56/0.23 | |
| oracle split, code merge | none | 32k | 0.68 | 1.00/0.90/0.87/0.60 | 0.53/0.60/0.43/0.37 | 0.88/0.84/0.69/0.40 | |
| 27B single agent | | 16k | 0.66 | 1.00/0.90/0.80/0.17 | 1.00/0.83/0.53/0.57 | 0.91/0.83/0.30/0.02 | |

- Schema fixes averages: the formula forces the planner to ask for a sum and a count, and code divides. 32-store averages are 0.67 against 0.17 for the prose tree and 0.37 for the oracle split.
- Schema loses at 32 stores on totals and customer totals. Workers get their per-store totals right 93% of the time, against 98-99% for oracle-split workers, and code merge needs all 32 right (0.93^32 is about 0.1). 20 of the 21 `bad_report`s at 32k are at 32 stores.
- At 16k, 63 of the schema's 75 `bad_report`s (peers: 88 of 117) are at 32 stores, where each worker gets about 440 tokens and many stop at the length limit before the JSON. This is the same worker floor as the tree.
- The 27B schema planner fails validation 16/360 times (12B: 1) and its customer-totals protocols are worse even at 4 stores (0.67 against 0.92).
- Peers with a 27B: 1 invalid protocol against 16 for the single 27B planner, and averages reach 0.87/0.90 at 16/32 stores. With the 12B, peers are below one planner (0.55 against 0.59). Peers' critical path is 2.2-2.8 times the schema's, mostly from the extra vote round.
- The pilot lifts 32-store totals (flat 0.30, tree 0.40, the best model-planned result) but averages stay low (0.10-0.40, against 0.60-0.73 for the 12B schema). With a 27B, the revised instruction keeps "no additional text" and workers again skip the running total (4-store totals 0.17; in the problem inspected the merger added the worker totals correctly and the sum was 2 off).
- Partial means were misleading in this run: problems finish roughly in width order, so peers read 0.66 at 275/360 and 27B peers 0.79 at 112/360.

### Findings

- **Structured messages beat prose.** A JSON protocol with code merge is the best single-planner system (12B, 0.59 against 0.49 for the prose tree) and has the shortest critical path in this run. The gain is in averages, where the formula enforces the right fields.
- **Self-organisation helps only with the bigger model.** Leaderless 27B peers are the best model-planned system (0.61), 0.05 below the 27B single agent, which had half the budget (16k), and 0.07 below the oracle. 12B peers do not beat one 12B planner.
- **Showing the planner a worker's output does not help.** Both 12B pilot systems are below the plain tree (0.46 and 0.44 against 0.49), and a 27B reviser keeps its over-specification.
- **No model-planned system beats the 27B single agent at a matched budget.** At 16k the best is the schema at 0.48. The remaining loss is at 32 stores, from per-store worker error that code merge compounds.

### Next tests

1. A sharper compute instruction in the schema protocol (running total), to lift per-store worker accuracy at 32 stores.
2. 27B single agent at 32k, so the 32k systems have a matched baseline.
3. The remaining items: merge-needs-everything question, another model family, confidence intervals.

## 2026-11-29: worker prompts, non-sum merge questions, `results/ledger_rows/` and `results/ledger_merge/`

**Caveat, added 11-29 midday (Natalia):** no fixed prompt should tell an agent how to work; that is the planner's job. Every system before the `_min` systems below carries a designer's method in its fixed prompts: the worker, merger, reconstructor, and single-agent prompts all say "step by step" and "When you add a list of numbers, add them one at a time, writing each running total." The row and checked variants in this section add more. So every result above and in this section is "with the designer's adding sentence", and the worker-prompt A/Bs measure how much that layer matters, not a system to propose. The `_min` runs (below, when finished) remove it.

Run overnight without supervision, 12B only, as asked: no bigger models, aim to falsify. Scratchpad scripts `ab_worker.py`, `ab_rows.py`, `ab_neutral.py` (per-store worker A/Bs), `rows.sh` and `merge.sh` (queues). 01:13 to 04:14 on 11-29, no failures.

### Per-store worker A/Bs

Each call is one worker on one store's ledger with a fixed instruction; the store's true value is computed from the ledger. "Sum" is the schema instruction for 32-store total questions (8 problems, 256 stores, from the 12B schema run); "filter" is the oracle instruction for 32-store `distinct` questions (below; 256 stores). 950-token cap.

| worker system prompt | sum | filter |
|---|---|---|
| plain (`WORK_PROMPT` / `SCHEMA_WORK_PROMPT`) | 0.93 | 0.55 |
| rows: "for each row, write the row, then the new running total it changes" | 0.97 | 0.12 |
| generic rows: "...then say whether it matters and what it changes" | 1.00 | 0.32 |
| neutral: the adding sentence removed | 0.97 | 0.19 |
| checked: adding sentence replaced by "check every condition the instruction names before you use the row" | 0.98 | 0.68 |
| oracle instruction, plain prompt (sum only) | 0.98 | |

- The schema workers' 32-store slips were skipped rows: the running total ends one amount short. Copying each row first fixes sums.
- Every wording that helps sums hurts or barely helps filters except "checked". The rows prompt makes filter workers add everything ("Lea, toys, 4: matters" on a food question); the neutral prompt makes them answer with no working (median 6 output tokens).
- The same holds in full runs on averages: with the rows prompt, oracle workers' per-store sums are wrong for 952 of 1,800 stores (plain: 454), because they add every row and ignore the category.

### Row workers on the main set

`hierarchy_schema_rows`, `peers_schema_rows`, `hierarchy_tree_rows`, `hierarchy_oracle_rows` are the earlier systems with the rows worker prompt. Target accuracy, 4/8/16/32 stores, 12B.

| system | budget | mean | total | average | customer totals | crit |
|---|---|---|---|---|---|---|
| schema, row workers | 32k | **0.75** | 0.93/0.90/0.80/0.80 | 0.80/0.80/0.83/0.80 | 0.93/0.66/0.52/0.24 | 343 |
| schema, row workers | 16k | 0.65 | 0.90/0.83/0.90/0.63 | 0.83/0.83/0.87/0.00 | 0.81/0.72/0.47/0.00 | 325 |
| peers, row workers | 32k | 0.67 | 0.90/0.90/0.83/0.67 | 0.73/0.60/0.70/0.87 | 0.76/0.56/0.46/0.12 | 1034 |
| tree, row workers | 32k | 0.59 | 1.00/0.97/0.97/0.93 | 0.37/0.13/0.30/0.03 | 0.80/0.78/0.66/0.12 | 668 |
| oracle split, row workers | 32k | 0.60 | 1.00/1.00/1.00/1.00 | 0.23/0.13/0.00/0.03 | 0.85/0.80/0.71/0.49 | 129 |
| oracle split, row workers | 16k | 0.59 | 1.00/1.00/1.00/1.00 | 0.13/0.10/0.03/0.00 | 0.88/0.79/0.70/0.47 | 129 |
| schema, plain workers | 32k | 0.59 | 0.87/0.63/0.43/0.07 | 0.73/0.73/0.60/0.67 | 0.92/0.74/0.53/0.13 | 388 |
| oracle split, plain workers | 32k | 0.68 | 1.00/0.90/0.87/0.60 | 0.53/0.60/0.43/0.37 | 0.88/0.84/0.69/0.40 | |
| 12B single agent | 16k | 0.30 | 0.40/0.27/0.00/0.00 | 0.73/0.43/0.03/0.10 | 0.88/0.64/0.12/0.03 | 652 |
| 27B single agent | 16k | 0.66 | 1.00/0.90/0.80/0.17 | 1.00/0.83/0.53/0.57 | 0.91/0.83/0.30/0.02 | 723 |

- Schema with row workers is the first model-planned system above the oracle split with plain workers (0.75 against 0.68) and above the 27B single agent (0.66, at 16k). At 16k it is 0.65, level with the 27B at the same budget; the loss is 32-store averages and customer totals, where 61 of 66 unreadable-report problems are, mostly from workers stopping at the length limit (the worker floor again).
- Row workers fix totals everywhere (oracle 1.00 at every width; tree 0.93 at 32 stores) and break averages wherever the instruction is prose: oracle 0.00-0.23, tree 0.03-0.37. In the schema the average is two fields (a sum and a count), and averages stay at 0.80-0.83; I have not checked why the row prompt keeps the filter there.
- So the gain is from the fixed worker layer, and it is specific to sums. The same prompt that lifts the schema to 0.75 drops the oracle split from 0.68 to 0.60.

### New questions whose merge is not a sum, `results/ledger_merge/`

`generate_ledger.py --types top_customer above distinct` (seed 7401, 30 groups, 8 rows, the same 4/8/16/32 stores; answers checked by an independent script):

- `top_customer`: which customer has the largest total. An argmax over customer totals, so small per-store slips often leave it right.
- `above`: how many customers have a total above T, with T the mean customer total. A threshold count. Answers cluster at 3-5: the constant answer 4 scores 0.50 overall and 0.67 at 32 stores.
- `distinct`: how many different customers made a category purchase of 8 or more. A union across stores; adding per-store counts overcounts.

The schema language had no way to count customers or pick one, so `hierarchy_protocol` and `peers_protocol` add `"reduce"` (`each`, `count`, `top`, `none`) and comparisons worth 1 or 0 (`spent > 20` with reduce `count`). Plain worker prompt. The original schema systems are unchanged.

Target accuracy, 4/8/16/32 stores, 32k, 12B.

| system | mean | top customer | above | distinct | crit |
|---|---|---|---|---|---|
| single agent | 0.57 | 0.87/0.73/0.60/0.63 | 0.70/0.43/0.47/0.10 | 0.93/0.77/0.43/0.23 | 846 |
| ensemble | 0.53 | 0.97/0.73/0.60/0.33 | 0.70/0.37/0.33/0.13 | 0.90/0.83/0.33/0.17 | 950 |
| oracle split, code merge | 0.55 | 0.97/0.90/0.83/0.87 | 0.90/0.80/0.63/0.47 | 0.13/0.03/0.03/0.03 | 137 |
| oracle split, row workers | 0.54 | 0.87/0.90/0.93/0.77 | 0.97/0.73/0.73/0.47 | 0.00/0.00/0.00/0.13 | 160 |
| oracle split, model merge | 0.47 | 0.93/0.80/0.50/0.53 | 0.83/0.67/0.30/0.27 | 0.17/0.07/0.27/0.27 | 686 |
| flat hierarchy (prose) | 0.51 | 0.87/0.70/0.70/0.53 | 0.77/0.70/0.20/0.23 | 0.47/0.30/0.30/0.30 | 1000 |
| tree (prose) | 0.50 | 0.80/0.63/0.73/0.63 | 0.80/0.47/0.63/0.03 | 0.47/0.30/0.23/0.23 | 1262 |
| protocol (schema + reduce) | 0.44 | 0.90/0.87/0.77/0.13 | 0.93/0.73/0.70/0.20 | 0.00/0.00/0.00/0.00 | 456 |
| peers, protocol | **0.60** | 0.90/0.93/0.93/0.00 | 0.93/0.87/0.87/0.17 | 0.57/0.57/0.30/0.20 | 1345 |

- **The 12B single agent is much stronger here than on the main set** (0.57 against 0.30), so the calibration that one agent fails the full task does not carry over. No system beats it by much: the best is peers at 0.60, and on `distinct` the single agent beats every split system at 4-16 stores (at 32, 0.23 against 0.20-0.30).
- **Filtering is the split systems' weak spot.** Oracle workers' `distinct` lists are right for about half the stores (A/B above). 279 oracle workers also wrote `customers = ...` without `REPORT:`; reading that line anyway lifts oracle `distinct` only to 0.17/0.03/0.07/0.13, so the loss is content. The single agent scans the rows with a yes or no each and is right.
- **Code merge helps where per-store slips are tolerated.** Oracle code merge on `top_customer` holds 0.87 at 32 stores; model merges fall to 0.53-0.63.
- **Every protocol for `distinct` was invalid** (120/120): the 12B asks for `combine: "count"`, which the language lacks. Peers recover some (3 proposals; 50 invalid problems).
- **Protocols fail at 32 stores** on `top_customer` and `above` (0.00-0.20): per-customer JSON reports hit the worker cap (93 of 1,920 workers for the single planner, 232 for peers), and one missing report sinks the problem. Peers have less left for workers after proposals and votes, so they fail more.
- At 32 stores every system is below the constant answer on `above` (0.67).
- These systems spend a fraction of the budget (protocol 6.0k of 32k on average), so the cap failures are a per-worker split, not a shortage.

### Findings

- **The fixed worker layer matters as much as the hierarchy.** One sentence in the worker prompt moves the schema system from 0.59 to 0.75 and the oracle split from 0.68 to 0.60. A layer designed around sums transfers badly: every wording tried that helps sums hurts filters, except a condition-check sentence.
- **Hierarchy gains depend on the question family.** On sums of many stores, a 12B schema hierarchy beats a 12B single agent by 0.45 (the single agent uses about 2k tokens at 8k or 16k, so its budget does not bind) and the 27B single agent. On filters and unions the 12B single agent is better, because it filters better than workers do.
- **The protocol language is part of the system.** A language without a count left every `distinct` protocol invalid; one with a count and comparisons is needed even for `above`.

### Next, running at the time of writing

`ladder.sh`: the reduce protocol with code-to-model feedback added in steps, on both sets at 32k, results in `results/ledger_ladder/` (main set) and `results/ledger_merge/` (merge set).

- `protocol_check`: a rejected protocol goes back to the planner once with code's reason (e.g. "combine must be sum, min, or max, not 'count'; to count rows or customers, have workers report counts and sum them, or report 1 or 0 and combine with max").
- `protocol_repair`: check, plus a store whose report is unreadable gets one more worker from the unused budget.
- `protocol_vote`: repair, plus a second worker per store; where the two disagree a third breaks the tie.

## 2026-11-29 afternoon: no designer method, agents do all merging, `results/ledger_min/` and `results/ledger_trace/`

### Decisions (Natalia)

- **No fixed prompt tells an agent how to do the task.** What to compute and how is the planner's job. Generic care is allowed: workers, mergers, and the single agent may be asked to work carefully and show their process.
- **Merging is done by agents, not code.** Code only formats and routes messages: it turns a JSON protocol into the worker instruction, reads a JSON report written without `REPORT:`, and accepts a merge instruction written as a JSON object. Code-merge results above are references only.
- **Narrative:** a ladder of self-organisation (single agent, leader with prose, leader with structured messages, leaderless peers, feedback loops) across task families (main set sums, merge-set questions, prose with returns), with accuracy and critical path.

### Code-merge feedback ladder (run before the decision, reference only)

`protocol_check`, `protocol_repair`, `protocol_vote` (designer prompts, code merge), 32k, 12B.

| system | set | mean | crit |
|---|---|---|---|
| protocol (reduce) | main | 0.54 | 388 |
| + check | main | 0.54 | 383 |
| + repair | main | 0.55 | 375 |
| + vote (second worker per store, third on disagreement) | main | 0.63 | 821 |
| protocol (reduce) | merge | 0.44 | 456 |
| + check | merge | 0.58 | 674 |

- On the main set the 12B never wrote an invalid protocol, so check never fired. The base and check runs therefore sent the same requests with the same seeds. Their means agree (0.54) but per-cell results differ by up to 0.20 (30 problems per cell): this is the provider's run-to-run noise, and differences of that size between single cells are not evidence.
- On the merge set, code's reason ("combine must be sum, min, or max, not 'count'...") fixed most invalid `distinct` protocols: 38/120 invalid against 120/120, accuracy 0.43 against 0.00.
- Redundant workers help (+0.08 over repair) at about twice the critical path. `protocol_repair` on the merge set was stopped at 137/360 when code merge was dropped.

### Prompt conditions for the agent-merged systems

- **adding** (every result before this section): "step by step" plus "When you add a list of numbers, add them one at a time, writing each running total" in worker, merger, and single-agent prompts.
- **none** (`_min` systems): role and communication format only. Planners are told: "Workers do exactly what your instruction says and nothing more, so the instruction must say how to work as well as what to report."
- **trace** (`_trace` systems): none, plus for workers, mergers, and the single agent: "Work carefully, and write out your process step by step, showing every calculation, before you give your result." Planners as in none.

Systems, all with agent merges: `single_agent`, the correct instruction with a tree of mergers (`hierarchy_tree_reconstruct`, the ceiling), a leader writing prose with a tree (`hierarchy_tree`), a leader writing JSON fields plus a merge instruction with a tree (`hierarchy_json_tree`: kinds `number`, `per_customer`, `names`), and three peers proposing prose instructions and voting, with a tree (`peers_tree`). Flat versions and the ensemble exist but were dropped from the queue for time.

### Results, main set, 32k, 12B

Mean target accuracy. The adding column is the closest earlier run: single agent at 16k (it uses about 2k tokens, so the budget does not bind), ceiling with a flat model merge.

| system | none | trace | adding |
|---|---|---|---|
| single agent | 0.44 | 0.49 | 0.30 |
| correct instruction, tree merge (ceiling) | 0.24 | **0.84** | 0.60 |
| leader, prose, tree | 0.30 | **0.58** | 0.49 |
| leader, JSON fields, tree | 0.12 | 0.35 | |
| peers, prose, tree | 0.30 | running | |

Trace, by width (4/8/16/32 stores):

| system | total | average | customer totals | crit |
|---|---|---|---|---|
| single agent | 0.93/0.60/0.03/0.00 | 0.97/0.73/0.43/0.43 | 0.93/0.70/0.14/0.01 | 670 |
| ceiling, tree | 0.97/0.97/0.87/0.67 | 0.93/0.83/0.93/0.97 | 0.97/0.99/0.93/0.06 | 990 |
| leader, prose, tree | 0.80/0.77/0.67/0.27 | 0.77/0.50/0.50/0.17 | 0.97/0.86/0.71/0.00 | 1157 |
| leader, JSON, tree | 0.87/0.67/0.60/0.30 | 0.57/0.27/0.33/0.20 | 0.16/0.17/0.03/0.00 | 1319 |

**Why the team fails with no method.** Workers given the correct instruction ("Add up the amounts of all rows, keeping a running total. Report one line: total = <number>"):

| | adding | none |
|---|---|---|
| store totals right | 0.99 | 0.51 |
| median output tokens | 79 | 8 |
| outputs with any working (> 40 tokens) | 0.78 | 0.00 |

A typical none output is `REPORT: total = 30` for a true 31. The mergers are fine: when the workers' reports would sum to the right answer, the merger tree is right 0.95 of the time (adding, flat: 0.93), but only 0.23 of problems have right reports (adding: 0.51).

**Why JSON loses once agents merge.** For customer totals, 22 of the 30 four-store protocols asked for a `names` list and one `number`, e.g. `{"customer": ["Kai", "Hana", "Fay", ...], "amount": 31}`, which loses who spent what. The mergers cannot rebuild per-customer totals from it. The prose leader asks for each customer's total (0.97 at 4 stores).

**32-store customer totals** stay low even at the ceiling (0.06): in 1 of 30 problems all 32 workers' tables were right. Per-store slips compound; the mergers are not the limit.

### Designer worker-prompt A/B (scratchpad `ab_checked.py`, recorded for completeness)

Per store, 32-store problems, oracle instructions, scored the way the oracle merge reads reports: plain (adding), checked (adding replaced by "For each row, check every condition the instruction names before you use the row"), and checked plus adding.

| prompt | csv total | csv distinct | prose total | prose distinct |
|---|---|---|---|---|
| plain | 0.98 | 0.52 | 0.62 | 0.40 |
| checked | 0.64 | 0.66 | 0.23 | 0.69 |
| checked + adding | 0.995 | 0.99 | 0.84 | 0.94 |

Without the adding sentence, checked workers wrote a `REPORT:` line per running total, and the oracle merge read the first. These are designer prompts, so under the decisions above they measure how much the worker layer matters, not a system.

### Findings so far

1. **With generic care, decomposition with agent merges works well.** The ceiling reaches 0.84 against 0.49 for the single agent, above every designer-prompt result (oracle with code merge 0.68, 27B single agent 0.66).
2. **A self-planned team beats the single agent without any task hints.** The leader's prose tree reaches 0.58 against 0.49. The gain is at 8-16 stores (16-store customer totals 0.71 against 0.14), and it costs 1.7 times the single agent's critical path.
3. **The gap to the ceiling is planning.** 0.58 against 0.84, mostly averages (0.50 against 0.83-0.93 at 8-16 stores) and 32 stores.
4. **Showing work is the precondition.** With no method, every split system collapses on totals (0.00-0.10), while the single agent stays at 0.44. The trace sentence adds 0.60 to the ceiling and 0.05 to the single agent.
5. **Structured messages reverse under agent merging.** With code merge JSON beat prose (0.59 against 0.49); with agents merging and the leader choosing the fields, JSON loses (0.35 against 0.58), because a fixed menu of shapes led the 12B to lossy messages.
6. **The old adding sentence handicapped the single agent** (0.30 with it, 0.44 without), so earlier hierarchy-vs-single gaps were inflated.

### Running at the time of writing

`core.sh`: peers tree on the main set, then the five core trace systems on the merge set and the prose set, then the remaining no-method runs. Scratchpad queues `minimal.sh`, `agents.sh`, `trace.sh` were stopped and replaced; finished files were kept and resumed.

### Not yet run on the chain task

- More groups per cell.
- A plan format where the planner names each chain's variables and code copies the equations, which would cut planner output and copying errors.

### Open items

- Tell Lily about the switch to Gemma, the wide-task design, and the reversed interdependence prediction.
- Check with Lia whether her runs depend on anything here. Nothing shared was changed.
- The OpenRouter key was pasted into the chat. Rotate it after the project.
- Code and results through 11-29 evening are committed. `.venv-or/` in the repo is a local environment and should not be committed.
- `__pycache__/` is tracked since commit b70e92e. It should be untracked and added to `.gitignore`.

## 2026-11-29 evening: full trace runs on three task families, 27B baseline, costs, `results/ledger_trace/`, `results/ledger_merge/`, `results/ledger_prose/`

Everything here is 12B at 32k unless marked 27B. Every agent prompt carries only the generic trace sentence. Agents do every merge. 360 problems per set (4/8/16/32 stores, 30 groups, three question types). The 32k budget is shared by the whole team.

### Accuracy on each set

| system | main (sums) | merge (top, above, distinct) | prose with returns |
|---|---|---|---|
| single agent, 12B | 0.49 | 0.54 | 0.44 |
| single agent, 27B | 0.59 | 0.55 | 0.42 |
| ensemble of 3, majority vote, 12B | 0.47 | - | - |
| leader writes a prose plan, tree of mergers | 0.58 | 0.50 | 0.46 |
| leader plan plus the further-processing rule | 0.58 | 0.59 | 0.41 |
| peers vote on a plan, tree of mergers | 0.46 | 0.50 | 0.42 |
| leader picks JSON fields, tree of mergers | 0.35 | 0.29 | 0.21 |
| team given the correct plan (ceiling) | 0.84 | 0.68 | 0.57 |

### The 27B and the ensemble

- **The ensemble spends 3x the tokens (6.2k against 2.1k) and gains nothing (0.47 against 0.49).** 160 of 360 problems had no majority. Spending more by repeating does not help; spending it on splitting does.
- **The 27B beats the 12B single agent only on the main set** (+0.10 [+0.06, +0.14]). On the merge set it is level (+0.01), and on prose with returns it is level (-0.02). Prose totals defeat both (27B 0.33/0.10/0.00/0.00).

### Can 12B teams beat the 27B? Paired bootstrap, 360 problems per set

| set | rule team - 27B | leader - 27B | rule team - leader |
|---|---|---|---|
| main | -0.02 [-0.07, +0.03] | -0.01 [-0.08, +0.05] | -0.01 [-0.06, +0.05] |
| merge | +0.03 [-0.03, +0.09] | -0.05 [-0.11, +0.00] | +0.08 [+0.04, +0.13] |
| prose | -0.01 [-0.06, +0.05] | +0.04 [-0.01, +0.11] | -0.05 [-0.10, -0.00] |

No team beats the 27B reliably on any set. The best self-planned teams match it, at 5-6x the dollar cost.

On the 120-problem subsets (groups 1-10), the rule team had looked ahead: on the merge set by +0.07 [-0.04, +0.18], and on the main set level with the 27B (-0.01) while beating the leader by 0.05. On the main set the full run erased the gain over the leader. Subset gaps of this size are within run-to-run noise.

### The further-processing rule

The rule has two parts.

- **For the leader:** "Ask workers for quantities that can be processed further across stores, such as sums, counts, or lists, not values that are already divided, rounded, or filtered by the question's final condition; the reconstructor does that last step once, at the end."
- **For middle mergers:** "Keep the combined report in the same form as the inputs, with nothing divided, rounded, or left out; the question's final step is done only at the end, not by you."

The rule is a generic decomposition principle, not a task method, but it is designer-written. Label it as such on the poster.

It fixes the lossy messages it targets:
- main-set averages rise to 0.80/0.53/0.37 at 8/16/32 stores, from 0.50/0.50/0.17;
- merge-set "above" rises to 0.40/0.37 at 8/16 stores, from 0.03/0.03;
- merge-set "distinct" at 16 stores rises to 0.80, from 0.63.

It breaks totals: main-set totals fall to 0.63/0.27/0.03, from 0.77/0.67/0.27. The cause is the merger sentence "same form as the inputs, nothing left out". Mergers pass per-store lines up instead of partial sums, and the final agent drops stores from the long list (one case summed 13 of 16 stores). At 16 stores, 14 of 30 final mergers under the rule were handed per-store lists, against 2 of 30 for the plain leader. The same happens on prose totals (0.33 against 0.50 at 4 stores). Next to try: the leader rule alone, with the plain trace merger, on fresh groups.

### Planner aids that failed (main-set subset, 120 problems)

The leader tree scores 0.554 on this subset. Every aid scored lower:
- backward planning (write the final step first, then what each worker must report): 0.468;
- rehearsal (the leader runs its instruction on the example ledger and revises it): 0.504;
- both: 0.476.

Rehearsal on one small example did not catch the lossy-message failures, plausibly because they only show up when reports from many stores are merged.

### Task families

- **The JSON leader collapses on every family** (0.35, 0.29, 0.21), so the result from the earlier section holds beyond sums. On prose, 23 of 360 plans were invalid.
- **Peers voting on a plan never beat the single leader** (0.46, 0.50, 0.42 against 0.58, 0.50, 0.46). They cost more and take longer (critical path about 1700 tokens against 1200-1300).
- **Prose with returns is where splitting helps least.** The ceiling is 0.57 and prose totals are low even with the correct plan (0.57/0.33/0.10/0.00). Likely per-worker reading of returns, not merging (per-store prose totals were 0.62-0.84 in the designer A/B above); not checked on these runs.
- **At 32 stores, self-planned teams run out of the shared budget** (29-31k of 32k tokens on average). This causes most length-limit and format errors there. The ceiling uses about 23k and keeps 0.39-0.56 at 32 stores.

### Cost on the main set

OpenRouter prices: 12B $0.05 in / $0.15 out per million tokens; 27B $0.08 / $0.16. The compute proxy is tokens times billions of parameters, per problem, in thousands.

| system | $ per 1k problems | compute proxy |
|---|---|---|
| 12B single agent | 0.206 | 25 |
| 27B single agent | 0.226 | 53 |
| leader tree | 1.265 | 174 |
| correct-plan team | 1.202 | 129 |
| peers | 1.523 | 210 |

On this task the 27B is the cheapest way to the accuracy the best 12B teams reach. The teams are also slower: their critical path is about 2x the single agent's.

### Findings so far

1. **Splitting can beat model size, but only with a good plan.** The correct-plan 12B team beats the 27B on every set (0.84, 0.68, 0.57 against 0.59, 0.55, 0.42).
2. **A self-planned 12B team at best matches the 27B.** Its gains over the 12B single agent are real on sums (+0.09 [+0.03, +0.15]) but do not reach the 27B. The leader's plans are the bottleneck.
3. **The leader's failures are lossy messages:** rounded per-store averages, names without amounts, thresholds applied before merging, partial sums replaced by long lists. Each rule that fixes one loss can create another.
4. **Ensembles, peer voting, JSON fields, backward planning, and rehearsal do not help a 12B leader.**

Figures: `make_figures.py` writes `figures/fig1_headline` to `fig5_time` (main set, PNG and PDF).

## 2026-11-30: which hierarchy is best where the single agent breaks, `results/ledger_shape/`

### Setup

- **Problems:** a fresh set (seeds 7616/7632 main questions, 7716/7732 merge questions), 20 groups at 16 and 32 stores. Generated with the generator default of **12 rows per store**, not the 8 of the earlier sets. That was an oversight, so this set is harder per store than the earlier ones and is not a replication of them. Every system ran on the same problems, so comparisons within the set hold.
- **Budget:** 2k tokens per store (32k at 16 stores, 64k at 32), so teams are not starved at 32 stores.
- **Prompts:** the trace sentence everywhere, and agents do every merge.
- **New systems:**
  - `hierarchy_tree2_*`: a merge tree with 2 inputs per merger instead of 4.
  - `hierarchy_ceo_trace`: a CEO instructs managers, each manager instructs and merges a group of 4 workers, and the CEO merges the group reports.
  - `tree_leader_rule`: the further-processing rule for the leader only, with plain trace mergers.

### Accuracy, 16 / 32 stores

| system | main | merge |
|---|---|---|
| 27B single agent | 0.22 / 0.19 | 0.52 / 0.27 |
| 12B single agent | 0.14 / 0.07 | 0.28 / 0.27 |
| correct plan, one merger | 0.63 / 0.36 | 0.65 / 0.58 |
| correct plan, tree of 4 | 0.86 / 0.74 | 0.60 / 0.57 |
| correct plan, tree of 2 | 0.84 / 0.71 | 0.55 / 0.50 |
| leader, one merger | 0.26 / 0.12 | 0.48 / 0.40 |
| leader, tree of 4 | 0.35 / 0.30 | 0.35 / 0.37 |
| leader, tree of 2 | 0.14 / 0.14 | 0.35 / 0.37 |
| CEO, managers, workers | 0.15 / 0.10 | 0.30 / 0.27 |
| peers vote, tree of 4 | 0.25 / 0.28 | 0.42 / 0.30 |
| leader rule only, tree of 4 | 0.33 / 0.18 | 0.60 / 0.45 |
| leader rule + merger rule, tree of 4 | 0.38 / 0.29 | 0.60 / 0.57 |

### Paired bootstrap, 16 and 32 stores pooled, both question sets

| comparison | difference |
|---|---|
| rule team - 27B | +0.16 [+0.09, +0.23] |
| leader tree - 27B | +0.05 [-0.03, +0.12] |
| leader tree - 12B single | +0.15 [+0.08, +0.23] |
| rule team - leader tree | +0.12 [+0.04, +0.19] |
| rule team - leader rule only | +0.07 [+0.01, +0.12] |
| CEO - leader tree | -0.14 [-0.21, -0.07] |
| leader, tree of 2 - tree of 4 | -0.10 [-0.16, -0.03] |
| peers - leader tree | -0.03 [-0.10, +0.04] |
| correct plan: tree of 4 - one merger | main +0.30 [+0.20, +0.40]; merge -0.03 [-0.12, +0.06] |
| correct plan: tree of 2 - tree of 4 | -0.04 [-0.10, +0.01] |

Per set, the rule team beats the 27B by +0.13 [+0.04, +0.23] on main and +0.19 [+0.08, +0.30] on merge.

### Findings

1. **With the single agent broken, a 12B team beats the 27B.** The best team is a leader with the further-processing rule plus mergers told to keep the inputs' form (`tree_mergeable`). The rule was chosen on the earlier sets, and this set was generated afterwards, so this is a fresh confirmation, though on 12-row stores. The team costs about 7x the 27B's tokens and about 2x its critical path.
2. **One planner beats more planners.** Adding a manager layer (CEO) costs 0.14. Peers voting on a plan gain nothing. Every extra agent who rewrites the instruction is another chance to lose something.
3. **Shape matters for sums, not for the other merges.** With the correct plan, a tree of mergers beats a single merger on sums (+0.30) but not on top, above, and distinct questions. Fan-in 2 is no better than fan-in 4, and slower. With a self-planned leader, the deeper tree loses 0.10, since each extra merge hop passes the leader's lossy format along again.
4. **The merger sentence helps here.** It broke totals on the 8-row sets, but here totals are lost earlier, at the workers (next point). What remains is its gain on averages and thresholds.
5. **On 12-row stores, totals fail at the workers, because the leader names no method.**
   - Under leader plans, workers' store totals are right 0.38-0.45 of the time; under the correct instruction ("keeping a running total"), 0.997.
   - Of the wrong reports in the leader tree on main-set totals, 155 of 173 copied every amount correctly and then added the 12 numbers in one line wrongly, usually by 1.
   - The leader's instruction asks for the total and says nothing about how to add (1 of 20 instructions mentions a method), so the trace sentence alone does not stop the slip at 12 terms.

   This is the clearest case so far of the gap between self-planned and correct plans being a missing working method in the plan.

## 2026-11-30 evening: a Haiku reference, failure modes, harness v2, the 27B leader rerun

### Haiku 5.5 single agent, `results/ledger_haiku/`

- **Setup:** groups 1-10 of the main and merge sets (120 problems each, 4-32 stores), 32k, the trace single-agent prompt, `anthropic/claude-haiku-5.5` through OpenRouter's `anthropic` endpoint.
- **Sampling differs from Gemma:** the Haiku endpoints accept no temperature, top_p, top_k, or seed, so it ran at Anthropic's defaults with `reasoning: {"enabled": false}`. The runner was `run_ledger.main()` with `run_wide.SAMPLING` replaced by that reasoning setting and `seed` dropped from each request body. That wrapper is not in the repo.
- **Content filter:** Anthropic's filter blocked 23 of 240 problems (empty output, scored wrong), mostly at 16 and 32 stores. 17 were blocked again on a retry, so it is mostly deterministic on plain ledgers. Without them Haiku scores 0.94 (main) and 0.96 (merge).
- **Cost:** about $0.15 for the pilot.

| set, system | 4 | 8 | 16 | 32 | all | median critical tokens |
|---|---|---|---|---|---|---|
| main, Haiku | 1.00 | 1.00 | 0.92 | 0.57 | 0.87 | 706 |
| main, 12B single | 0.96 | 0.72 | 0.28 | 0.11 | 0.52 | 668 |
| main, 27B single | 0.89 | 0.88 | 0.47 | 0.24 | 0.62 | 662 |
| main, 12B correct plan | 0.88 | 0.90 | 0.92 | 0.53 | 0.81 | 985 |
| merge, Haiku | 1.00 | 0.93 | 0.87 | 0.60 | 0.85 | 796 |
| merge, 27B single | 0.83 | 0.70 | 0.33 | 0.23 | 0.53 | 708 |
| merge, 12B correct plan | 0.97 | 0.70 | 0.70 | 0.47 | 0.71 | 1464 |

Haiku alone beats every 12B organisation, including the correct-plan team: +0.07 [+0.00, +0.13] on main, +0.14 [+0.03, +0.26] on merge. It is a reference ceiling, not another rung of the Gemma ladder.

### Failure modes of the 12B teams (32k, main and merge sets, existing runs)

1. **Weakest link: nothing checks anything.** With the correct plan each worker errs 1.4-2.2% of the time at every width, and the share of problems with every worker right matches 0.98 to the power of the number of stores: predicted 0.89 / 0.72 against observed 0.93 / 0.74 at 8 / 16 stores (main), 0.72 against 0.69 at 16 (merge). Up to 16 stores the number of wrong workers per problem fits independent slips; at 32 errors cluster, from cut-off workers.
2. **Coordination tax.** Every worker gets its own copy of the role text and the plan. At 32 stores the leader team spends about 11.5k tokens on those copies against 2.2k of ledger data; the correct plan's short instruction costs 3.7k. Leader teams' workers at 32 stores are left about 300 output tokens and 35-59% of them hit the length limit, against 4-8% with the correct plan; 63-94% of those problems have at least one cut-off worker.
3. **Some final steps do not split.** `above` needs every customer summed across all stores before the threshold, so the last merger redoes the hard part. The correct-plan team scores 0.60 at 4-8 stores and 0.17 at 16-32, as the single agent does (0.63 / 0.15), and its merger lost correct reports in 39 of 120 `above` problems against 0 of 120 `distinct`.
4. **Workers or mergers, with the correct plan.** Of wrong answers, workers' reports were wrong in 48 and the merger lost correct reports in 20 (main); 68 and 47 (merge). On merge at 8-16 stores the merger is the main failure (46 of 59); at 32 it is all workers.
5. **The plan is a single point of failure.** At 4-8 stores, where workers are not starved, the self-planned leader scores 0.78 on totals against 0.97 with the correct plan, and 0.63 against 0.88 on averages.

### Harness v2, `team_v2*` and `reconstruct_R` in `run_ledger.py`

Built on `tree_mergeable`, with four switches, none of which says how to do the task:

- **R:** two workers per store. Where both report and the reports differ (compared by code after removing case, spacing, and markdown, only to decide whether to call an agent), a checker settles the store. A store with one usable report keeps it.
- **C:** the leader who writes the instruction also answers, continuing its own conversation with the merged reports.
- **F:** before answering, the final agent may write `ASK: Store k: ...` or `ASK: all stores: ...` once; each question goes to a fresh call with that store's instruction, ledger, and report.
- **Q:** a prompt prefix shared by a round's calls is charged once, as prompt caching bills it. Results now carry `charged_tokens`; for older systems it equals `total_tokens`.

`reconstruct_R` is the correct plan with R. `run_wide.py` now counts later turns of a conversation in the local token count, and retries Cloudflare 520-524 errors, which DeepInfra returned for hours.

**Live checks on 6 problems (4 and 32 stores) changed R twice:**

- Shown both workers' outputs, a checker repeated worker A's slip on a 4-store total and endorsed it. The checker now works the store alone first, with exactly a worker's prompt, and only then sees the two short reports.
- Working alone, the checker made the same slip again: it dropped one 9 of the adjacent pair "9, 9" and got 44 instead of 53. **The same model on the same ledger repeats the same error**, so redundancy only catches random slips.
- A worker that wrote "REPORT:" with nothing after it counted as missing; it is now "(empty)".
- At 2k tokens per store, two copies leave each worker about 415 output tokens against about 1160 for one copy, and on long plans up to 63 of 64 workers were cut off, while 19-34k of the 64k went unused in reserves. **Decision: run v2 without a budget for now** (10M tokens, so only the provider's 16k output cap applies), with the references rerun the same way.

### No-budget results, main set, `results/ledger_v2/` (partial)

Same 120 problems as the Haiku pilot. The no-budget `tree_mergeable` had not reached 32 stores when this was written.
### No-budget results, `results/ledger_v2/`

Same 120 problems per set as the Haiku pilot (groups 1-10). Everything 12B without a budget except the Haiku and 32k rows. Critical and charged tokens are medians.

**Main set**

| system | 4 | 8 | 16 | 32 | all | critical tokens | charged tokens |
|---|---|---|---|---|---|---|---|
| Haiku single, 32k | 1.00 | 1.00 | 0.92 | 0.57 | 0.87 | 706 | 2.0k |
| team_v2, no budget | 0.93 | 0.80 | 0.57 | 0.47 | 0.69 | 1551 | 13.5k |
| tree_mergeable, no budget (86 problems) | 0.87 | 0.88 | 0.48 | | 0.75 | 1250 | 8.5k |
| tree_mergeable, 32k | 0.80 | 0.82 | 0.53 | 0.13 | 0.57 | 1340 | 12.1k |
| 12B single, 32k | 0.96 | 0.72 | 0.28 | 0.11 | 0.52 | 668 | 1.7k |

- team_v2 minus Haiku: -0.18 [-0.27, -0.10]. Minus the 32k leader team: +0.12 [+0.02, +0.23]. Minus the 12B single: +0.17 [+0.07, +0.29].
- Against `tree_mergeable` without a budget, on the problems both have finished: +0.02 [-0.10, +0.12]. **So far the gain looks like the removed budget, not v2's features.**
- Without a budget the two copies rarely disagree (median 0-1 disputed stores per problem), so the checker seldom runs, and the leader asked a question in 1 of 120 problems. No call reached the 16k output cap.

### 27B leader over 12B workers, rerun with current prompts, main set, 32k

| system | 4 | 8 | 16 | 32 | all |
|---|---|---|---|---|---|
| 27B leader, 12B team (`hierarchy_tree_trace`) | 0.88 | 0.68 | 0.47 | 0.03 | 0.51 |
| 12B leader, 12B team | 0.84 | 0.71 | 0.63 | 0.14 | 0.58 |
| 27B single | 0.93 | 0.88 | 0.38 | 0.19 | 0.59 |

The 27B leader is worse than the 12B leader, -0.07 [-0.12, -0.01], and than the 27B alone, -0.08 [-0.13, -0.03]. Its instructions are longer (median 1348 characters against 1065), consistent with failure mode 2: it collapses at 32 stores. This is a 27B leader under a 32k budget, not a 27B leader in general. The merge set and `tree_mergeable` with a 27B leader are still running.

### Open

- No-budget queue: `tree_mergeable` at 32 stores, the correct plan, `reconstruct_R`, the 12B single, then the ablations `team_v2_noR`, `team_v2_noC`, `team_v2_noF`, on both sets.
- 27B leader on the merge set; the 8-row replication of the shape set.
- Check whether the two copies agree because they make the same slip, which would explain why R seldom fires.

## 2026-11-30 night: swarm scaling against single agents at matched accuracy, `results/swarm/`

### Goal

Place a swarm and a single agent in the plane of Ord's "Swarm Scaling": x = cost ratio (swarm / single tokens), y = time ratio, both log scale. Ord's model puts a swarm of N at time ratio N^-lambda and cost ratio N^(1 - lambda), so lambda = 1 is perfect parallel speed-up at no extra cost and lambda = 0 is N times the cost for no speed-up. The comparison is at matched accuracy, and the swarm model stays fixed while the single agent varies, giving one curve per baseline.

### Setup

- **Problems:** 100 merge questions (`top_customer`, `above`, `distinct`) at 16 stores, 8 rows, `generate_ledger.py --seed 1130`, in `results/swarm/problems.jsonl`. An independent resolver agreed with all 100 answers. Merge questions, because the 12B single agent's accuracy on the main questions at 16 stores (0.16) left no range of a to compare over.
- **Swarm:** Qwen3-14B with thinking off, `tree_mergeable` generalised to N workers holding 16/N consecutive stores each (`run_swarm.py`, `tree_steps`). N = 16 is `tree_mergeable` exactly. For N < 16 only the sentences saying what one worker sees change ("the ledgers of 4 stores"); nothing about how to work is added. Mergers group 4 reports, so N = 2 and 4 go straight to the reconstructor, N = 8 has one merge level and N = 16 has two. `merge_steps` in `run_ledger.py` gained `per=1` so a report covering several stores is labelled "Stores 1-4".
- **Single agents:** the `single_agent_trace` prompt. Qwen3-14B, Qwen3-32B and Qwen3-30B-A3B, each with thinking off and on, plus Qwen3-235B-A22B-2507, which has no thinking switch. OpenRouter has no Qwen3 near 50B. Sampling follows the Qwen3 model cards: 0.6 / 0.95 / top-k 20 with thinking, 0.7 / 0.8 / 20 without.
- **Seeds:** 16 per single agent, 3 per swarm size N = 2, 4, 8, 16. Seed index k uses sampling seeds from 42 + 1000k.
- **No budget:** no agent is told one, and no call is capped below the endpoint's own limit. The only limit is a 200k-token safety limit per run, logged as `status: safety_limit` and counted as a failure.
- **Provider:** DeepInfra fp8 priority endpoints through OpenRouter, no fallbacks. A smoke test confirmed that thinking off gives 0 reasoning tokens, that output tokens include the thinking tokens, and that the local Qwen token count matches the provider's to within 1 token.
- **Equal load:** every job keeps 64 calls in flight (`--inflight`). A single agent runs 64 problems at once and a tree of N runs 64 / N, so both sides see the same provider load. The thinking-on jobs for a model start only after its no-thinking jobs finish.

### Time measures

The pilot below showed that wall time and ideal time can disagree by more than 2x, so each run now logs several measures (`run_swarm.py`, `TIME_MEASURES`). Calls are streamed, which gives each call's time to first token. Each call also records the calls it waited for: a merger waits for its own 4 workers, not the whole previous round.

| measure | what it is |
|---|---|
| `wall_seconds` | stopwatch around the whole run |
| `span_seconds` | first call sent to last reply received |
| `round_seconds` | slowest call per round, summed (the old `critical_seconds`) |
| `dag_seconds` | critical path through the dependency graph, measured call seconds |
| `dag_call_seconds` | the same with failed attempts and retry waits |
| `dag_decode_seconds` | the path with decoding time only |
| `dag_first_token_seconds` | the path with time to first token only: queueing and reading the prompt |
| `model_seconds` | the path with each call's latency predicted per model: fixed delay + cost per prompt token + cost per output token, fitted on serial calibration runs (`swarm_analysis.py`, `latency_fit`) |
| `ideal_time` | Ord's ideal time: output tokens, longest call per round |
| `dag_output_tokens`, `dag_tokens` | the critical path in output tokens, and in prompt plus output tokens |

`model_seconds` removes load and provider noise but keeps real speed differences between models, so it is the measure meant for comparing different single agents. `ideal_time` counts tokens and cannot tell a 14B from a 235B.

### Analysis (`swarm_analysis.py`)

- **Matched accuracy:** a run's tokens or time to solve is its value if correct, infinity if not. A configuration solves a problem when most of its seeds are correct, valued at the median over the correct seeds. Q(a) is the a-quantile over the 100 problems, and the ratio point at accuracy a is (Q_tokens swarm / single, Q_time swarm / single).
- **Equal seed counts:** the single agent's side uses a random 3 of its 16 seeds, redrawn inside the bootstrap, so both sides use 3 seeds.
- **Analysis 1:** one curve per N for a from 0.20 to the lower final accuracy, smoothed over 10 levels, with a 90% band from 2000 problem resamples and the implied lambda at each a.
- **Analysis 2:** ensembles of N = 1-16 simulated from the 16 seeds of the swarm's own model (majority vote; any-correct verifier with and without early stopping). These are compared with the measured tree at a = 0.3, 0.4 and 0.5, and lambda is fitted from time and from cost separately. The fit has no intercept against the same model, and one against a different single agent, whose ratio at N = 1 is not 1.
- **Checks:** `test_swarm_analysis.py` (9 tests). On synthetic data built with lambda = 0.5, both analyses recover lambda = 0.50 ± 0.01. Ensembles of identical runs give lambda = 0. The latency fit recovers known coefficients and the right critical path.

### Pilot on the existing one-seed Gemma logs (`swarm_pilot.py`, `figures/swarm_pilot/`)

`tree_mergeable` 12B against `single_agent_trace` 12B and 27B, b32000, 90 problems per width. In these logs N is the number of stores, so each N is a different problem width; the fits mix swarm size with difficulty and are illustration only.

- The swarm was slower than the single agent nearly everywhere. Merge set against the 12B at a = 0.3-0.5: 4-6x the tokens, 3-4x the wall time, 1.5-1.8x the ideal time at 4 and 8 stores, and 0.85-0.89x ideal time at 16 stores. Fitted lambda was negative for time and near 0-0.25 for cost.
- **Wall time and ideal time disagreed by up to 2.4x** against the 12B (merge, 8 stores). The cause is not stragglers: in the median run the slowest worker was also the one with the most output. The cause is speed. On the same model and provider, single-agent calls decoded at 75-79 tokens/s and swarm worker calls at 38-45, because a swarm put many calls in flight at once. The swarm also pays the fixed cost of a call 3-4 times in sequence. Hence equal in-flight load, decode-only time and the fitted latency above.

### Status at the time of writing

Running in the background, with every job retrying under `--resume` (logs in `results/swarm/logs/`):

1. Qwen3-14B no thinking: the single agent and the tree at N = 2, 4, 8, 16.
2. The no-thinking single agents: 32B, 30B-A3B, 235B.
3. Thinking-on single agents, each after its model's no-thinking jobs.
4. Serial latency calibration, 20 problems per model and mode plus 5 serial N = 16 tree runs, into `results/swarm_calibration/`.

Per-run accuracy over the first runs (mostly seed 0, so preliminary):

| configuration | accuracy |
|---|---|
| 14B single | 0.66 |
| tree N = 2 / 4 / 8 / 16 | 0.55 / 0.64 / 0.78 / 0.69 |
| 32B single | 0.57 |
| 30B-A3B single | 0.74 |
| 235B single | 0.93 |

No run had reached the safety limit, and about $1.35 had been spent. When the runs finish: report how far the time measures disagree before plotting, then draw the plots and write `RESULTS.md`.
| correct plan, tree of 4 | 0.93 | 0.90 | 0.85 | 0.84 | 0.88 | 1036 | 8.4k |
| correct plan + R (`reconstruct_R`) | 0.97 | 0.93 | 0.83 | 0.77 | 0.88 | 1130 | 12.0k |
| team_v2 | 0.93 | 0.80 | 0.57 | 0.47 | 0.69 | 1551 | 13.5k |
| team_v2 without R | 0.89 | 0.63 | 0.64 | 0.52 | 0.67 | 1299 | 8.9k |
| team_v2 without C | 0.96 | 0.67 | 0.67 | 0.32 | 0.66 | 1830 | 14.3k |
| team_v2 without F | 0.93 | 0.88 | 0.68 | 0.29 | 0.70 | 1709 | 15.3k |
| tree_mergeable | 0.87 | 0.88 | 0.48 | 0.38 | 0.65 | 1550 | 11.3k |
| 12B single | 0.91 | 0.64 | 0.17 | 0.05 | 0.44 | 620 | 1.7k |
| tree_mergeable, 32k | 0.80 | 0.82 | 0.53 | 0.13 | 0.57 | 1340 | 12.1k |

**Merge set**

| system | 4 | 8 | 16 | 32 | all | critical tokens | charged tokens |
|---|---|---|---|---|---|---|---|
| Haiku single, 32k | 1.00 | 0.93 | 0.87 | 0.60 | 0.85 | 796 | 2.0k |
| correct plan, tree of 4 | 0.97 | 0.67 | 0.63 | 0.53 | 0.70 | 1404 | 9.2k |
| correct plan + R | 0.97 | 0.77 | 0.53 | 0.60 | 0.72 | 1937 | 12.9k |
| team_v2 | 0.97 | 0.77 | 0.70 | 0.50 | 0.73 | 2539 | 21.0k |
| team_v2 without R | 0.90 | 0.77 | 0.53 | 0.50 | 0.68 | 1838 | 12.1k |
| team_v2 without C | 0.93 | 0.87 | 0.77 | 0.57 | 0.78 | 2395 | 17.3k |
| team_v2 without F | 0.90 | 0.87 | 0.70 | 0.63 | 0.78 | 2889 | 20.2k |
| tree_mergeable | 0.87 | 0.80 | 0.73 | 0.50 | 0.72 | 1914 | 15.1k |
| 12B single | 0.90 | 0.57 | 0.40 | 0.23 | 0.53 | 895 | 1.7k |

Paired bootstrap over (stores, group), 120 problems:

| comparison | main | merge |
|---|---|---|
| team_v2 - tree_mergeable | +0.04 [-0.04, +0.12] | +0.01 [-0.07, +0.08] |
| team_v2 - without R | +0.02 [-0.06, +0.10] | +0.06 [-0.01, +0.12] |
| team_v2 - without C | +0.04 [-0.06, +0.14] | -0.05 [-0.14, +0.04] |
| team_v2 - without F | -0.01 [-0.09, +0.07] | -0.04 [-0.13, +0.04] |
| team_v2 - correct plan | -0.19 [-0.29, -0.08] | +0.03 [-0.04, +0.12] |
| team_v2 - 12B single | +0.25 [+0.13, +0.37] | +0.21 [+0.12, +0.29] |
| team_v2 - Haiku | -0.18 [-0.27, -0.10] | -0.12 [-0.20, -0.03] |
| best ablation - Haiku | -0.18 [-0.25, -0.11] (without F) | -0.07 [-0.16, +0.03] (without C or F) |
| correct plan - Haiku | +0.01 [-0.08, +0.10] | -0.15 [-0.26, -0.03] |
| correct plan + R - correct plan | +0.00 | +0.02 |

Findings:

1. **v2's features add nothing measurable.** Against `tree_mergeable` with the same unlimited budget it is +0.04 and +0.01, and no switch's ablation is clearly different from zero on either set. The earlier +0.12 over the 32k team was the removed budget.
2. **R seldom fires.** The two copies disagree on a median of 0 (main) and 1 (merge) stores per problem, and adding R to the correct plan changes nothing (+0.00, +0.02). With the budget gone, slips are rare enough, or shared enough, that a second copy rarely sees a different answer.
3. **F seldom fires.** The final agent asked a question in 0-4 of 120 problems in every variant.
4. **Without a budget, the correct plan matches Haiku on the main set** (0.88 against 0.87, +0.01 [-0.08, +0.10]), at about 1.5x Haiku's critical path. The 12B workers are enough; the remaining main-set gap to Haiku is the plan.
5. **On the merge set the plan is not the gap.** The self-planned teams equal or beat the correct plan (0.72-0.78 against 0.70), and the best are 0.07 short of Haiku with intervals that include zero. What remains is the merge step itself at 8-32 stores, which no plan removes (failure mode 3).
6. **Haiku is about 4-10x cheaper in charged tokens and 1.5-3.5x shorter in critical path** than any team that comes near it. Haiku's 0.87 / 0.85 count its 23 filter-blocked problems as wrong.

### 27B leader over 12B workers, rerun with current prompts, 32k

Full sets, 360 problems each, in `results/ledger_{trace,merge}/gemma-3-12b-it_plan-gemma-3-27b-it/`.

| set, system | 4 | 8 | 16 | 32 | 27B leader | 12B leader | difference |
|---|---|---|---|---|---|---|---|
| main, `hierarchy_tree_trace` | 0.88 / 0.84 | 0.68 / 0.71 | 0.47 / 0.63 | 0.03 / 0.14 | 0.51 | 0.58 | -0.07 [-0.12, -0.01] |
| main, `tree_mergeable` | 0.88 / 0.86 | 0.72 / 0.79 | 0.52 / 0.52 | 0.03 / 0.13 | 0.54 | 0.58 | -0.04 [-0.09, +0.01] |
| merge, `hierarchy_tree_trace` | 0.96 / 0.93 | 0.62 / 0.57 | 0.53 / 0.42 | 0.02 / 0.09 | 0.53 | 0.50 | +0.03 [-0.01, +0.07] |
| merge, `tree_mergeable` | 0.86 / 0.94 | 0.79 / 0.71 | 0.64 / 0.64 | 0.00 / 0.04 | 0.57 | 0.59 | -0.01 [-0.06, +0.03] |

Per-width cells are 27B leader / 12B leader. **A bigger leader does not help**: one clear loss and three differences near zero. On the main set the 27B leader is also worse than the 27B alone (0.59), -0.08 [-0.13, -0.03]. Its instructions are longer (median 1348 characters against 1065), consistent with failure mode 2, and every 27B-led team collapses at 32 stores. This is a 27B leader under a 32k budget, not a 27B leader in general.

### The shape set with 8 rows per store, `results/ledger_shape8/`

The 12-row shape set rerun with the intended 8 rows (fresh problems, 20 groups at 16 and 32 stores, 2k tokens per store, the same systems plus `tree_steps` and `tree_mergeable_steps`, whose leader is told to say how workers should break up long calculations).

**Accuracy, 16 / 32 stores**

| system | main | merge |
|---|---|---|
| 27B single agent | 0.38 / 0.17 | 0.43 / 0.35 |
| 12B single agent | 0.22 / 0.10 | 0.48 / 0.32 |
| correct plan, one merger | 0.70 / 0.30 | 0.50 / 0.47 |
| correct plan, tree of 4 | 0.91 / 0.72 | 0.53 / 0.43 |
| leader, one merger | 0.36 / 0.07 | 0.58 / 0.53 |
| leader, tree of 4 | 0.62 / 0.43 | 0.47 / 0.45 |
| leader rule only, tree of 4 | 0.50 / 0.31 | 0.57 / 0.42 |
| leader rule + merger rule (`tree_mergeable`) | 0.57 / 0.39 | 0.70 / 0.52 |
| leader told to break up steps (`tree_steps`) | 0.45 / 0.32 | 0.53 / 0.40 |
| `tree_mergeable_steps` | 0.55 / 0.39 | 0.53 / 0.43 |
| peers vote, tree of 4 | 0.47 / 0.34 | 0.38 / 0.38 |
| CEO, managers, workers | 0.35 / 0.22 | 0.27 / 0.27 |

**Paired bootstrap, 16 and 32 stores pooled**

| comparison | main | merge | both |
|---|---|---|---|
| leader tree - 27B | +0.25 [+0.17, +0.34] | +0.07 [-0.01, +0.14] | +0.16 [+0.10, +0.22] |
| `tree_mergeable` - 27B | +0.21 [+0.12, +0.31] | +0.22 [+0.12, +0.30] | +0.21 [+0.15, +0.28] |
| `tree_mergeable` - leader tree | -0.04 [-0.14, +0.06] | +0.15 [+0.05, +0.25] | +0.05 [-0.02, +0.13] |
| `tree_mergeable` - leader rule only | | +0.12 [+0.06, +0.18] | +0.10 [+0.04, +0.15] |
| CEO - leader tree | -0.24 [-0.34, -0.16] | -0.19 [-0.29, -0.10] | -0.22 [-0.28, -0.15] |
| peers - leader tree | -0.12 [-0.23, -0.01] | -0.07 [-0.17, +0.03] | -0.10 [-0.17, -0.03] |
| correct plan: tree of 4 - one merger | +0.32 [+0.21, +0.42] | +0.00 [-0.09, +0.09] | +0.16 [+0.08, +0.23] |
| leader: one merger - tree of 4 | | +0.10 [-0.01, +0.20] | -0.11 [-0.19, -0.03] |
| `tree_steps` - leader tree | -0.14 [-0.24, -0.04] | +0.01 [-0.10, +0.12] | -0.07 [-0.14, +0.01] |
| `tree_mergeable_steps` - `tree_mergeable` | -0.01 [-0.13, +0.10] | -0.12 [-0.23, -0.02] | -0.07 [-0.15, +0.01] |

**What replicates from the 12-row set, and what does not:**

1. **Replicates: a 12B team beats the 27B single agent where the single agent breaks**, by +0.16 to +0.21 pooled.
2. **Replicates, and the strongest result: one planner is best.** A manager layer costs 0.22 and peers voting on the plan 0.10.
3. **Replicates: shape matters for sums only.** A merge tree beats one merger by 0.32 on the main set with the correct plan and gains nothing on top, above, and distinct.
4. **Partly replicates: the rules.** The merger rule helps on merge questions (+0.15 over the plain leader tree, +0.12 over the leader rule alone) but not on sums (-0.04). Its 12-row gain on sums came from 12-term additions at the workers, which 8-row stores do not have.
5. **New: telling the leader to say how to break up calculations does not help**, and costs 0.14 on sums with the plain tree. Naming a method for the leader does not supply the method the 12-row diagnosis found missing.

### Open

- Check whether the two copies agree because they make the same slip, which would explain why R seldom fires.
