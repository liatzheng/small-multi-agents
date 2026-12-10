# First-reader handoff comparison

The intervention changes only the system instruction of the reader with the first-hop passage. It requests a clue, a short verbatim quote, its passage ID, and an open question for the second reader. It allows a final-answer fact when its quotation supports it. The generated handoff is passed through verbatim, including deviations from the requested format. The second reader and final answerer retain their original prompts and report order. Each run reuses and charges the corresponding original plan.

The design uses the frozen 60 MuSiQue questions and both model configurations, with base seeds 42, 142, and 242 and reader ceilings of 384 and 768 tokens. The limits remain 7,168 tokens per call and 14,000 input plus output tokens per policy. Baseline answers and grades come from the original replication. The primary endpoint is answer equivalence under its rubric. For each model and allowance, compare the new team separately against the old team and the single agent. Use the original question-clustered sign-flip test and bootstrap intervals, with Holm adjustment across the eight contrasts. Count a consistent advantage when the new policy leads at all three seeds and the adjusted two-sided p-value is below 0.05. Pooled counts across settings are descriptive.

## Reproduce the comparison

The committed baseline outputs provide the plans, single-agent answers, old-team answers, and original answer decisions. The new run folder contains a raw record per question, model and seed, plus the decisions for newly observed non-exact answers. Those decisions were made with the model, seed and allowance omitted from the review batches. The reviewer knew the new policy was under evaluation.

From the repository root, the score table can be rebuilt offline using the Python standard library.

```sh
python3 scripts/score_qa_quoted_handoff.py --out /tmp/quoted-handoff-score
```

For an offline replay that verifies request signatures and token budgets, use the same Python environment and pinned tokenizers as the original replication. Set the two tokenizer paths in the command below. Replay needs no API credential.

```sh
python scripts/run_qa_quoted_handoff.py --gemma-tokenizer "$gemma_tokenizer" --qwen-tokenizer "$qwen_tokenizer" --replay
```

For fresh inference, omit `--replay` and supply `--out` with a new directory. The runner reads the provider credential from the environment or prompts privately, checkpoints completed generations, and resumes interrupted runs. The scorer's `--dir` selects the new results. Use `--pending` to list any answers that need a new reference-equivalence decision, then save those decisions by key as 0 or 1 in that directory's `review_decisions.json`.

[Original design and pinned tokenizers](../qa_replication/README.md) · [Inference runner](../../scripts/run_qa_quoted_handoff.py) · [Scoring and audit](../../scripts/score_qa_quoted_handoff.py) · [Results](RESULTS.md)

## What changed in the reader reports

On the Tanzania question, Qwen at seed 42 previously wrote a report for both readers and declared the representative's name missing. With the new handoff, it quoted the passage identifying Tanzania and asked who represented the country at the UN. The second reader found Modest Jonathan Mero in D07. This succeeded at both report ceilings. [New trace](runs/qwen3-14b--42--2hop__39954_65371.json) · [Original trace](../qa_replication/runs/qwen3-14b--42--2hop__39954_65371.json)

On the Saul question, Qwen at seed 142 identified Saul and asked for his spouse. The second reader still said her name was unavailable. Both batches contained evidence identifying Ahinoam, and the single agent answered correctly at both ceilings. [New trace](runs/qwen3-14b--142--2hop__49887_573255.json) · [Original trace](../qa_replication/runs/qwen3-14b--142--2hop__49887_573255.json)
