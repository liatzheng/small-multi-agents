# Direct answers from the second reader

[Results and per-seed counts](RESULTS.md) · [Scored evaluations](answer_review.jsonl) · [Direct-answer generations](runs/)

The team pays for its original question-only plan and the matching single agent’s saved first-half notes. Its second reader gets that plan, those notes and the ten second-half passages in their original order. It produces the scored short answer with citations. That is the last call. The single-agent control also answers from the notes and ten passages, with its original self-note framing. The two policies differ in the presence and cost of the plan and in their final prompt wording. [Single-agent protocol](../../scripts/run_qa_replication.py) · [Direct-reader prompt](../../scripts/run_qa_direct_reader.py)

The frozen 60 MuSiQue questions each have 12 settings. Gemma 3 12B and Qwen3-14B use the original DeepInfra routes through OpenRouter, sampling parameters, base seeds 42, 142 and 242, and first-half note ceilings of 384 and 768. The direct reader uses the same 128-token final-answer ceiling and answer-stage seed (base seed plus three) as both comparison policies. Each call fits a 7,168-token window and the whole policy has a 14,000-token input-plus-output budget. Each run pins its upstream saved-notes file by SHA-256. Shared or cached outputs incur their full logical token charge.

The primary outcome is the original reference-equivalent answer score. Previously graded answers retain their scores. New non-exact answers were deduplicated within question and reviewed with model, seed and ceiling hidden. The comparison with the single agent uses the previously specified five-percentage-point noninferiority margin. Paired two-sided 95% percentile intervals resample the 60 whole questions, retaining all 12 settings per question. This experiment follows an analysis of losses on these same questions. [Scoring and intervals](../../scripts/score_qa_direct_reader.py) · [Prior study design](../qa_handoff_holdout/README.md)

## Previously audited reader misses

The direct reader answered 38 of the 49 previously audited misses correctly. It recovered 36 of 42 runs whose old second report omitted the answer or gave a wrong one, and two of seven whose report gave partial or misassigned evidence. These are conditional recovery rates on the earlier loss set. The full comparison covers all 720 settings. To reproduce this count, match the indicated categories in the parent audit to the direct-reader grades by question, model, base seed and ceiling. [Parent audit with run links](../qa_second_report_holdout/SINGLE_CORRECT_TEAM_WRONG.md) · [Review of the 49 saved notes](../qa_second_report_holdout/SAVED_NOTES_IN_49_READER_LOSSES.md) · [Direct-reader grades](answer_review.jsonl)

## Reproduction

Use the [pinned tokenizers and Python environment](../qa_replication/README.md). From the repository root, check token allowances, replay the frozen requests offline, and regenerate the scores.

```sh
python scripts/run_qa_direct_reader.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --check
python scripts/run_qa_direct_reader.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --replay
python3 scripts/score_qa_direct_reader.py --out /tmp/qa-direct-reader-scores
```

For new provider generations, omit the mode flag and select a new directory with `--out`. The runner reads `OPENROUTER_API_KEY` from the environment or prompts privately. Use the scorer’s `--dir` to point at the new directory and `--pending` to list unseen answers. Put their keyed 0/1 reference-equivalence decisions in that directory’s `review_decisions.json` and rerun the scorer.
