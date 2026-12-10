# Results index

Start with the primary comparison for each study. Historical runs used a different protocol or serving setup; pilots are development checks, not final evaluations. Run commands from the repository root.

## Qwen and Gemma swarm scaling

- **Primary: 2/4/8/16 workers vs. the rerun solo ladders.** [Qwen plot](qwen-gemma-2-4-8-16/matched-accuracy-solo-rerun/qwen-matched-accuracy.png) · [Gemma plot](qwen-gemma-2-4-8-16/matched-accuracy-solo-rerun/gemma-matched-accuracy.png) · [Tables and excluded points](qwen-gemma-2-4-8-16/matched-accuracy-solo-rerun/).
- **Inputs and logs:** [100-question corpus](swarm/problems.jsonl) · [Swarm logs](qwen-gemma-2-4-8-16/) and [manifest](qwen-gemma-2-4-8-16/manifest.json) · [Primary solo logs](qwen-gemma-2-4-8-16-solo/single/) and [manifest](qwen-gemma-2-4-8-16-solo/manifest.json) · [Qwen3-32B logs](qwen-gemma-2-4-8-16-solo-qwen32/single/) · [Cloudflare Gemma logs](qwen-gemma-2-4-8-16-solo-cloudflare/single/). The plots label the lower Qwen3-32B output cap and the Cloudflare serving route.
- **Reproduce:** `python scripts/plot_swarm_scaling_ratios.py` regenerates the primary figures without API calls. See the [live-run setup](../README.md#matched-qwen-and-gemma-swarms) for dependencies and runner commands.
- **Historical and pilot:** [Superseded plots against older solo baselines](qwen-gemma-2-4-8-16/matched-accuracy/) · [Original Qwen plots](../figures/swarm/) and [logs](swarm/) · [Latency calibration](swarm_calibration/) · [Matched pilot](qwen-gemma-2-4-8-16-pilot/) · [Early pilot plots](../figures/swarm_pilot/).

## Ledger aggregation and scaling studies

| Study | Findings and raw runs | Reproduction |
| --- | --- | --- |
| Ledger aggregation: main, trace, merge, and prose | [Headline figure](../figures/fig1_headline.png) · [By store count](../figures/fig2_by_width.png) · [Latency](../figures/fig5_time.png) · [Main logs](ledger_main/) · [Trace](ledger_trace/) · [Merge](ledger_merge/) · [Prose](ledger_prose/) | `python scripts/make_figures.py --out runs/ledger-figures`; [worklog and protocols](../docs/WORKLOG.md) |
| Ledger follow-ups: dependence, hierarchy, and failure modes | [Hierarchies](../figures/fig6_hierarchies.png) · [Haiku reference](../figures/fig7_against_haiku.png) · [Interventions](../figures/fig8_interventions.png) · [Dependence](ledger_depth_full/) · [Leader](ledger_lead/) · [Protocols](ledger_protocol/) · [Shape](ledger_shape/) · [Replication](ledger_shape8/) · [Haiku logs](ledger_haiku/) · [Harness v2](ledger_v2/) | Same figure command; the [worklog](../docs/WORKLOG.md) documents individual run settings and additional development runs. |
| Store-count scaling (**archived and pilot**) | [Archived eight-store plot](../experiments/store-scaling/archived-eight-stores.png) · [Design preview](../experiments/store-scaling/design-preview.png) · [Pilot traces](../experiments/store-scaling/pilot-traces.jsonl) · [Pilot trials](../experiments/store-scaling/pilot-trials.csv) | [Reporting script](../experiments/store-scaling/report.py) |
| Paradigm 3 cost and capability (**separate analysis**) | [Cost/speed plot](../experiments/paradigm3-scaling/cost-speed.png) · [Capability ratios](../experiments/paradigm3-scaling/capability-ratios.png) · [Measured endpoints](../experiments/paradigm3-scaling/measured-endpoints.csv) · [Matched scores](../experiments/paradigm3-scaling/matched-scores.csv) | [Fit script](../experiments/paradigm3-scaling/fit.py) · [Ratio script](../experiments/paradigm3-scaling/capability_ratios.py) (requires source data) |

## Small-context QA

Start with the fresh MuSiQue replication. The study directories contain the raw runs; their READMEs document the protocol, inputs, and replay or inference commands.

| Study | Findings | Protocol and reproduction |
| --- | --- | --- |
| **Fresh MuSiQue replication** | [Results](qa_replication/RESULTS.md) | [Replay instructions](qa_replication/README.md#reproduce-the-per-seed-results) |
| Handoff holdout | [Results](qa_handoff_holdout/RESULTS.md) | [Study README](qa_handoff_holdout/README.md) |
| Quoted handoff | [Results](qa_quoted_handoff/RESULTS.md) | [Study README](qa_quoted_handoff/README.md) |
| Saved notes | [Results](qa_saved_notes_holdout/RESULTS.md) | [Study README](qa_saved_notes_holdout/README.md) |
| Second report | [Results](qa_second_report_holdout/RESULTS.md) | [Study README](qa_second_report_holdout/README.md) |
| Direct reader | [Results](qa_direct_reader_holdout/RESULTS.md) | [Study README](qa_direct_reader_holdout/README.md) |
| Window limits | [Results](qa_window/RESULTS.md) | [Study README](qa_window/README.md) |
| Token budget | [Results](qa_budget/RESULTS.md) | [Study README](qa_budget/README.md) |
| Document length | [Results](qa_length/RESULTS.md) | [Study README](qa_length/README.md) |
| **Initial pilot** | [Results](qa_pilot/RESULTS.md) | [Study README](qa_pilot/README.md) |

## Arithmetic chains and wide planning

| Study | Findings and raw runs | Reproduction |
| --- | --- | --- |
| Chain calibration and ten-pair pilot | [Chain calibration](chain_calibration/) · [Ten-pair pilot](pilot_10_pairs/) | [Calibration protocol](chain_calibration/README.md) · [Pilot commands](pilot_10_pairs/README.md) · [Notebooks](../notebooks/) |
| Wide planner development | [Calibration](wide_calibrate/) · [Initial planner](wide_planner/) · [Planner v2](wide_planner_v2/) | [Run settings](../docs/WORKLOG.md) · [Runner](../scripts/run_wide.py) |
| **Basic CLI smoke logs** | [Solo](single_agent_smoke.jsonl) · [Ensemble](ensemble_smoke.jsonl) · [Hierarchy](hierarchy_smoke.jsonl) | [CLI examples](../README.md) |
