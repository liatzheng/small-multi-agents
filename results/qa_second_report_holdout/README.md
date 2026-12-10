# Only the second reader’s report goes to the final answerer

Use the same 60 MuSiQue questions and all 720 matched settings from the [saved-notes experiment](../qa_saved_notes_holdout/README.md). Reuse the exact planner response, single-agent first-batch notes and second reader’s report for each question, model, decoding seed and reader ceiling. Charge their full input and output tokens. The final system instruction, original question, report header, surviving reader label, role-specific decoding seed and maximum answer length are preserved. The final user message omits the first reader’s report entry. The second reader can quote or paraphrase its input naturally.

Both models use their original DeepInfra routes and sampling parameters. Base seeds are 42, 142 and 242, reader ceilings are 384 and 768 tokens, the per-call window is 7,168 tokens, the final output ceiling is 128 tokens, and the total budget is 14,000 tokens. A final call that cannot fit counts as a miss.

Compare final calls skipped and paired reference-equivalent accuracy with the two-report saved-notes team. Measure the remaining gap to the single agent, using the earlier five-point noninferiority margin and a paired two-sided 95% bootstrap interval resampling whole questions with all twelve settings together. Grade previously unseen non-exact answers against the original references, reusing earlier review decisions for matching answers. Report accuracy separately on previously skipped settings and those where both teams could generate a final answer. This is a follow-up on the same 60 questions used to motivate the change.

[Results and per-seed breakdown](RESULTS.md) · [Graded answers](answer_review.jsonl) · [Recorded final calls](runs/)

## Reproduction

From the repository root, use the [pinned tokenizers and Python environment](../qa_replication/README.md). The check command calculates affordability offline, and replay verifies the saved model requests and budget charges.

```sh
python scripts/run_qa_second_report.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --check
python scripts/run_qa_second_report.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --replay
python scripts/score_qa_second_report.py --out /tmp/qa-second-report-scores
```

For live inference, omit the mode flag and give the runner a new output directory with `--out`. The scorer accepts this directory with `--dir`. Use `--pending` to list unseen answers, then store their binary equivalence decisions by key in that directory’s `review_decisions.json`. Each run references the original upstream calls by signature and SHA-256 of the matching saved-notes run file.
