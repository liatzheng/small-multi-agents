# Replication across new MuSiQue questions and decoding seeds

We compare the existing two-window single agent with the four-call split-reader team on 60 previously unused MuSiQue development questions. The two models are Gemma 3 12B (DeepInfra BF16) and Qwen3-14B (DeepInfra FP8, thinking disabled). The per-call window is 7,168 tokens and the total budget is 14,000 input plus output tokens per policy and question. Both policies receive the same ten-document halves in the same order, with the labeled first hop in the first half. No prompt identifies the supporting documents. The single agent retains its written notes between its two calls. The team makes a question-only plan, sends the first reader's report to the second reader, and answers from the two reports. We preserve the [earlier prompts and sampling settings](../qa_window/README.md).

## Sample and design

We shuffle the eligible 20-document, two-hop MuSiQue questions with sample seed 79307. We exclude question-text duplicates and any case sharing a decomposition ID with the pilot or an already selected case. The old document shuffling seed (2823) and the [article-extension procedure](../qa_length/README.md) are unchanged. Every original evidence paragraph remains verbatim. Each full prompt must exceed the window on both tokenizers. One sampled bundle, `2hop__131818_161450`, failed this check before inference. We replaced it with the next eligible presampled reserve. The fresh sample is held fixed across all conditions. Full prompts ranged from 8,510 to 12,151 tokens across the two tokenizers. Plain half-document prompts ranged from 2,678 to 6,150 tokens. The runner separately metered the actual prompts with their instructions and handoffs.

Test both note/report ceilings from the first experiment, 384 and 768 tokens, on both models. Planner and final-answer output caps remain 128. Base decoding seeds are 42, 142 and 242. The existing role offsets are applied to the same roles on each run. The hard window and total remaining budget can reduce the available output allowance. Both arms see all 20 documents exactly once if their calls fit. An unaffordable stage is retained in the audit with an empty response. Each method is charged for every call it uses. Within the same question, model and seed, a call may be reused when its complete messages, seed and maximum output are identical. No new sampling occurs on a replay. Configurations and work items are interleaved in deterministic shuffled order.

## Analysis defined before model inference

Report the number correct at each seed, paired split-only and single-only successes, and the mean difference in percentage points across seeds. Use the earlier reference-equivalence rubric. Review novel answers with model, note allowance, seed and policy hidden. Accept clear equivalents and reject competing or contradictory answers. Also report strict benchmark exact match, token F1, usage and truncation. Each question contributes one paired difference averaged over its three seeds. The 180 paired observations per setting represent 60 questions. Scores reflect the supplied references. Some questions have questionable references. The question about the starting meridian has a latitude as its reference. This distinction matters when interpreting absolute accuracy.

Call an advantage consistent for a given model and note ceiling if splitting scores higher at **each of the three seeds** and a two-sided question-clustered paired sign-flip test passes Holm correction at 0.05 across all four model–allowance settings. Flip all three seed differences for a question together. Compute the exact discrete null distribution by dynamic programming. Show unadjusted 95% paired percentile bootstrap intervals for each mean difference, resampling whole questions 20,000 times. Seed-level outcomes and counts of questions favoring the same method on all three seeds are descriptive. A single advantage at one seed is insufficient to establish consistency. These seeds share documents and underlying model weights.

[Results](RESULTS.md) · [Answer review](answer_review.jsonl) · [Frozen corpus](cases.jsonl.gz) · [Wikipedia revision manifest](wiki_revisions.json) · [Model call records](runs/)

The expanded Wikipedia excerpts are adapted from English Wikipedia contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Source attribution and revision history are accessible at `https://en.wikipedia.org/w/index.php?oldid=REVISION_ID` using each manifest entry. The [original benchmark attribution](../qa_pilot/README.md) applies to the retained benchmark paragraphs.

## Reproduce the per-seed results

Run these commands from the repository root on macOS or Linux with Python 3.9 or later. The scorer uses the standard library and the committed calls and review decisions. This rebuilds the per-seed table, paired tests and question-level scores offline.

```sh
output_dir=$(mktemp -d)
python3 scripts/score_qa_replication.py --out "$output_dir"
cmp results/qa_replication/RESULTS.md "$output_dir/RESULTS.md"
cmp results/qa_replication/answer_review.jsonl "$output_dir/answer_review.jsonl"
```

To replay the exact model requests offline, install the tokenizer version used for the run and download the two pinned tokenizer files. The runner verifies their hashes and checks every request against the recorded response with the same prompt, seed and output allowance.

```sh
python3 -m venv .venv-qa
. .venv-qa/bin/activate
python -m pip install tokenizers==0.22.2
tokenizer_dir=$(mktemp -d)
curl -fL https://huggingface.co/unsloth/gemma-3-4b-it/resolve/bf46152c47f5dd20b896357cb51abc4c03b8ee8c/tokenizer.json -o "$tokenizer_dir/gemma.json"
curl -fL https://huggingface.co/Qwen/Qwen3-14B/resolve/40c069824f4251a91eefaf281ebe4c544efd3e18/tokenizer.json -o "$tokenizer_dir/qwen.json"
python scripts/run_qa_replication.py --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json" --replay
```

For a fresh paid run, use a new output directory with the frozen input corpus. The runner reads `OPENROUTER_API_KEY` from the environment or prompts for it privately. Repeating the command resumes completed work. New generations can differ at the same seed.

```sh
run_dir=$(mktemp -d)
cp results/qa_replication/cases.jsonl.gz results/qa_replication/review_decisions.json "$run_dir/"
python scripts/run_qa_replication.py --dir "$run_dir" --gemma-tokenizer "$tokenizer_dir/gemma.json" --qwen-tokenizer "$tokenizer_dir/qwen.json"
python scripts/score_qa_replication.py --dir "$run_dir" --pending
```

For each new answer listed by `--pending`, record its `key` as 1 or 0 in the run directory’s `review_decisions.json` using the rubric above. Then run `python scripts/score_qa_replication.py --dir "$run_dir"`. The frozen corpus is sufficient for both replay and fresh inference. The optional corpus builder uses `mwparserfromhell==0.7.2` and fetches Wikipedia revisions available at preparation time. [Corpus builder](../../scripts/prepare_qa_replication.py) · [Inference runner](../../scripts/run_qa_replication.py) · [Scorer](../../scripts/score_qa_replication.py)
