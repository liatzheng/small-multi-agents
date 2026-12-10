# Reading twenty documents with a 7,168-token context window

The experiment uses the same long versions of 30 MuSiQue questions, Gemma 3 12B and Qwen3-14B as the [shared token budget study](../qa_budget/README.md). Within each model and question all policies have 7,168 tokens of context per call and 14,000 input-plus-output tokens across calls. The harness enforces the window by counting the rendered chat prompt and limiting the requested completion before calling the same hosted models. This tests the information available in a smaller context using existing endpoints. Every prompt, note, report and response counts toward its policy’s total, including repeated text.

## Comparisons

- **Single agent, one window.** Rank whole documents using the previous study’s lexical ranker with the question alone, reserve 128 tokens for answering, and pack in the highest-ranked documents that fit. Present them in their original order. The ranker inspects the text locally without model tokens or supporting-passage labels.
- **Single agent, two windows.** Read the first ten documents, write up to 384 tokens of notes, then answer using those notes and the remaining ten. The second call has both the notes and the second batch in its context. Only the written notes carry over from the first batch.
- **Split team, four calls.** A planner sees just the question. The first reader sees its ten documents and the plan. The second reader sees its own ten, the plan and the first report. A final call sees both reports and answers. Both ten-document policies receive the identical partition and order, with the benchmark’s first supporting passage in the first batch. Neither prompt discloses which passage is labeled as support.

The one-window baseline measures the value of reading the rest of the collection. The main comparison is the two-window single agent versus the split team, within each model. Both read every original document once. The earlier team used these same prompts, endpoints, seeds and output caps. The runner reconstructs each request and reuses the recorded response only after verifying the messages, seed, maximum output, usage and source log. All four calls are fully charged to its 14,000-token allowance. The two single-agent policies are generated afresh. Planning and final answers allow 128 output tokens and notes and reader reports allow 384, subject to the remaining caps. Available tokens are a ceiling. Policies may use different amounts.

## Analysis

Score whether the final answer matches a published reference in meaning. One assistant reviews previously unseen answers with model and policy hidden. Reuse previous judgments for identical responses to the same question, accept normalized exact matches and unambiguous equivalents, and reject conflicting answers. Also report strict exact match and benchmark answer token F1. Pair by question, use two-sided exact McNemar tests, and apply Holm correction to the two primary model comparisons. The one-window comparisons are descriptive. Each model runs once per question and policy. Document counts and evidence coverage are audited from the input log. The earlier country-versus-county annotation discrepancy still applies.

To check the window geometry offline, run the following from the repository root. Drop `--check` for inference. Existing completed pairs are reused when their run settings match.

```sh
python scripts/run_qa_window.py --gemma-tokenizer /path/to/gemma3-tokenizer.json --qwen-tokenizer /path/to/qwen14-tokenizer.json --check
python scripts/score_qa_window.py
```

[Corpus and article sources](../qa_length/README.md) · [Results](RESULTS.md) · [Raw calls](runs/) · [Reviewed predictions](answer_review.jsonl)

## Follow-up on note length

After the primary run, Gemma had used the entire 384-token note allowance in 22 of 30 two-window answers. We repeated both Gemma policies on all 30 questions with a 768-token limit for both self-notes and team reader reports. Window size, shared budget, batch order, prompts, seed, model, plan and answer limits stay fixed. Identical requests reuse the original responses and are fully metered. This exploratory sensitivity check was chosen after the primary results. Run `python scripts/run_qa_window_notes.py --gemma-tokenizer /path/to/gemma3-tokenizer.json` to reproduce it from the primary runs.


## Interpretation of the recorded run

With 384 tokens for notes, the Gemma team led the two-pass single agent 13–9. Qwen favored the two-pass agent 14–7. With 768 tokens for notes, Gemma’s single agent led 13–10. None of these paired differences reached the 0.05 significance threshold. The two ten-document policies spent similar totals, between 12,518 and 12,982 tokens per question on average across the model and note settings. A smaller window created a need to move information between calls. In this pilot, both a single agent’s notes and a team’s reports could serve that purpose.

Strict exact match uses the benchmark extractor and requires a labeled answer. Gemma’s two-pass primary outputs often gave their answer in prose and received zero strict exact matches. The main scores credit unambiguous reference-equivalent answers. These figures come from one reviewed, fixed 30-question sample.
