# Independent test of the four-field reader handoff

Before inference we chose sampling seed 79308, the next integer after the development-cohort seed. The sampling frame and article-extension procedure match the earlier MuSiQue experiment. Exclude the original pilot, all questions used to develop the new handoff, normalized duplicate question text, and questions sharing either decomposition ID with an excluded or selected question. Draw 60 cases plus ordered reserves. Replace a candidate only if the full context fits a model's window or a document half fails the original window check. Freeze the question IDs, article revisions, corpus, and prompts before inference. The two team methods share the same question-only plan within each model and seed.

Evaluate all three unchanged methods on every question using Gemma 3 12B and Qwen3-14B, base seeds 42, 142, and 242, and reader/note ceilings of 384 and 768. Each method has 7,168 tokens per call and 14,000 total input plus output tokens per evaluation. Use the same DeepInfra routes, sampling parameters, role-specific seed offsets, and score rubric. Use reference-equivalent answer accuracy as the primary endpoint. Deduplicate novel answers within question and grade them with model, seed, allowance, and method masked. Keep strict exact match and actual token usage as secondary measures.

For the overall comparisons, weight each of the twelve settings equally within each question. Calculate paired two-sided 95% percentile bootstrap intervals by resampling the 60 whole questions 20,000 times with seed 79307. Interpret “beats the old team” as the lower bound of the difference exceeding zero. Interpret “keeps up with the single agent” as the lower bound exceeding −5 percentage points, a practical margin chosen for this run. Report the estimated differences and intervals regardless of those thresholds. By model and allowance, retain the prior consistency criterion of leading at all three seeds with a question-clustered two-sided sign-flip test at Holm-adjusted p < 0.05 across eight contrasts.

## Sample and reproducibility

The size check replaced `2hop__156700_73244` with the first eligible reserve before any model calls. The frozen long-document cases retain all original evidence paragraphs. The Wikipedia revision manifest records the sources of the added prose. On the two tokenizers, full-document prompts ranged from 7,775 to 12,121 tokens and ten-document prompts from 1,825 to 6,149. The [source benchmark and document attribution](../qa_replication/README.md) apply to the [fresh corpus](baseline/cases.jsonl.gz) and the [article manifest](baseline/wiki_revisions.json).

From the repository root, the saved generations and shared answer decisions suffice for offline scoring. The following command writes the tables and the outcome for every matched evaluation.

```sh
python3 scripts/score_qa_holdout.py --out /tmp/qa-holdout-score
```

For offline request replay, use the two [pinned tokenizers and Python environment](../qa_replication/README.md) with the original inference scripts. Assign their local paths to `gemma_tokenizer` and `qwen_tokenizer`.

```sh
study=results/qa_handoff_holdout
python scripts/run_qa_replication.py --dir "$study/baseline" --gemma-tokenizer "$gemma_tokenizer" --qwen-tokenizer "$qwen_tokenizer" --replay
python scripts/run_qa_quoted_handoff.py --baseline "$study/baseline" --out "$study/handoff" --gemma-tokenizer "$gemma_tokenizer" --qwen-tokenizer "$qwen_tokenizer" --replay
```

For fresh provider generations, copy the frozen corpus into a new study's `baseline` folder and run the same two inference commands there without `--replay`. The scripts charge cached plans to each team's logical budget. The scorer's `--dir` selects that study. Use `--pending` for any new non-exact answers, saving their equivalence decisions by key in its top-level `review_decisions.json`. During this experiment, baseline and new-team calls were interleaved across questions. One reviewer assessed unique answers from the three methods against the references, with condition labels hidden.

The corpus-builder options for this sample are `--selection-seed 79308 --exclude results/qa_replication/cases.jsonl.gz` alongside the usual source cache, Wikipedia cache, tokenizer paths and destination. Wikipedia can change when the builder fetches live revisions. Use the frozen corpus to reproduce the exact inputs.

[Comparison and per-seed results](RESULTS.md) · [Scoring code](../../scripts/score_qa_holdout.py) · [Per-evaluation outcomes](answer_review.jsonl)
