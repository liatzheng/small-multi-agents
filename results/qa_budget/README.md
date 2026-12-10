# Shared token budgets on long MuSiQue documents

[Scores and paired comparisons](RESULTS.md) · [Raw calls and passage choices](runs/)

This sweep uses the 30 long-input questions from the [document-length experiment](../qa_length/README.md), their 20-document bundles (about 12,000 tokens per full read), and their original assignments of ten documents per reader. Each question, model, method and budget gets a single sampled trajectory. The two models are Gemma 3 12B and Qwen3-14B. Both use the original DeepInfra endpoints, Qwen non-thinking mode, sampling settings, and role seeds.

## Conditions

Every model input and output is charged to a shared per-question cap of 14,000, 18,000, 22,000, or 26,000 tokens. The last cap is a control where two full readings should fit. Calls with identical messages, model, seed, sampling and maximum generation length within a question are run once and fully charged in each condition that uses them. Limits are 128 output tokens for planning and answers, and 384 for each reader report. The API receives the smaller of the output limit and the remaining allowance after the prompt. An unaffordable prompt is skipped and logged.

- **Single agent with selective rereading.** The agent first reads all 20 documents. The second call receives its own complete draft and the full set if that fits. Otherwise it sees whole documents ranked by citations in the draft, then by IDF-weighted word overlap with the question and draft. Question terms and title matches receive greater weight. Selected passages appear in their original order. The selector runs locally over the supplied text, uses no supporting-passage labels and reserves 128 tokens for the final answer. The first answer stands if no document fits.
- **Single agent, full reads only.** This control uses the same draft. It revises the answer only if a full second reading fits. When it cannot reread, it returns the completed first answer. We also record the one-read score for every budget.
- **Split readers.** A question-only plan goes to both readers, the reader holding the labeled first hop sends its report to the other reader, then a final call combines both reports. As in the earlier experiments, the benchmark supplies this favorable handoff direction. The readers get all ten assigned documents. They spend from the same remaining pool as the other team calls. The reported budget includes the plan and both reports.

## Scoring and scope

The main comparison is split readers versus the single agent with selective rereading at each tight cap, within each model. Report the number of questions matching the reference in meaning, paired split-only and single-only correct counts, and two-sided exact paired p-values with Holm adjustment across these six comparisons. Also report the 26,000-token control, the full-reads-only policy, strict exact match, benchmark answer token F1, completion and token usage, documents reread, and coverage of the two supporting documents on the second pass. Coverage is calculated after inference and has no effect on selection. A single assistant reviews unique new answers with method, budget and model hidden, reusing the prior equivalence rubric and decisions for identical answers to the same question. Conflicting alternatives or a contradiction about the relevant person, role, or event count as an incorrect answer. A known question asks for a country while its reference names a county. All answers are scored against the benchmark.

The cap is a total token allowance across calls. Each model can take the full bundle in a single context. This experiment does not test a model context window smaller than the original input. Local document ranking adds unmetered CPU work, and the split strategy receives the benchmark handoff direction. Repeated budgets use the same cases and often the same calls, so they do not supply independent replications.

From the repository root, reproduce the live sweep or regenerate the report from saved outputs with these commands.

```sh
python scripts/run_qa_budget.py --gemma-tokenizer /path/to/gemma3-tokenizer.json --qwen-tokenizer /path/to/qwen14-tokenizer.json
python scripts/score_qa_budget.py
```


## Reading the recorded results

At 14,000 tokens Gemma scored 9/30 on its first full pass, 14/30 after a selective reread, and 13/30 using split readers. Qwen scored 12, 11, and 7 respectively. At 22,000, Gemma’s team led its selective reread 13–12, with eight split-only successes and seven reread-only successes. The team also led 13–11 in the 26,000 control, where all second reads fit. No tight-budget difference reached the 0.05 significance threshold after correction.

Sampling variability matters at this scale. The earlier long-input run at 32,000 tokens gave Gemma 14/30 on a full reread and 13/30 on splitting. This run generated fresh responses with explicit per-role output caps. Its 26,000-token control is the matched reference for this sweep. Gemma’s strict exact-match score is particularly sensitive to omitted answer labels, so the report gives strict scoring and reviewed answer equivalence side by side. [Previous long-input results](../qa_length/RESULTS.md)
