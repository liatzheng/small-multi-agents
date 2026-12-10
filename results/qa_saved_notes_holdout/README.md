# Saved single-agent notes as the split team’s handoff

[Results and per-seed breakdown](RESULTS.md) · [Scored answers](answer_review.jsonl) · [Model calls](runs/)

This follow-up reuses the 60 questions in the [fresh handoff study](../qa_handoff_holdout/README.md). The unit of comparison fixes question, model, seed, and reader ceiling. In each of the 720 settings, the team pays the recorded input and output cost of its original question-only plan and the single agent’s matching first-batch note generation. The complete saved notes replace the first reader’s report wherever the original team would see it. The second reader gets the original plan, notes, and second batch. The final answerer gets the question and the two reports. Only the downstream calls require new inference.

Gemma 3 12B and Qwen3-14B retain their pinned DeepInfra routes, original sampling and role-specific seeds (base 42, 142, 242), 384- and 768-token reader ceilings, 7,168-token per-call window, and 14,000-token total input-plus-output cap. Longer handoffs can leave less room for the final call. All held-out questions and previously graded controls are used, including settings where the single agent was wrong.

The primary endpoint is the original reference-equivalent answer score. Reuse prior decisions for identical answers within a question and grade novel non-exact answers with model, seed, and limit hidden. Compare the saved-notes team with both the four-field team and the single agent using paired 95% intervals over whole questions (20,000 bootstrap samples). Report the original five-percentage-point noninferiority criterion separately from the observed gap. This intervention was chosen after examining errors on this cohort.

From the repository root, use the environment and tokenizers in the [replication instructions](../qa_replication/README.md). The commands below use the same `tokenizer_dir` variable as those instructions.

```sh
python scripts/run_qa_saved_notes.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --check
python scripts/run_qa_saved_notes.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --replay
python scripts/score_qa_saved_notes.py --out /tmp/qa-saved-notes-score
```

For fresh inference, omit the mode flag and set `--out` to a new study directory. Set `OPENROUTER_API_KEY` in the process environment or enter the credential at the private prompt. For grading a new run, pass the same directory to the scorer with `--dir` and use `--pending` to list answers requiring review.

## Follow-up on the first-reader errors

Of the 50 previously audited runs where the single agent was right and the four-field team’s first reader missed the clue, the saved-notes team answered 33 correctly and 17 incorrectly. That subset spans 19 questions. For the full 99 settings where only the single agent had been correct, it recovered 50. To check the 33, select the 50 rows labeled “Missed the intended clue” in the earlier trace audit and match each row’s question ID, model, seed, and reader ceiling to the saved-notes grades. [First-reader audit](../qa_handoff_holdout/FRESH_HANDOFF_LOSSES.md) · [Saved-notes grades](answer_review.jsonl)
