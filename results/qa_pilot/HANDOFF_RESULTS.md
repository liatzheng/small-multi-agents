# Does passing the first report to the second reader help?

Thirty two-hop MuSiQue questions, two readers per question, and the same 32,000-token cap per team. The primary outcome is exact answer match using the original pilot scorer. The two conditions within each model share the exact same plan and source-reader response. [Log](handoff.jsonl) · [Initial pilot](RESULTS.md)

| Model | Reader schedule | Exact answers | After format review | Answer F1 | Second report mentions gold answer | Mean tokens | Mean sequential output tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | Parallel | 7/30 | 7/30 | 0.369 | 16/30 | 3,536 | 238 |
| Gemma 3 12B | Sequential | 10/30 | 10/30 | 0.457 | 18/30 | 3,584 | 297 |
| Qwen3-14B | Parallel | 5/30 | 5/30 | 0.229 | 10/30 | 3,261 | 137 |
| Qwen3-14B | Sequential | 7/30 | 7/30 | 0.262 | 10/30 | 3,341 | 188 |

- **Gemma 3 12B.** The handoff changed 4 answers from incorrect to correct and 1 from correct to incorrect. The difference was +10.0 percentage points (two-sided exact paired sign test, p = 0.375).
- **Qwen3-14B.** The handoff changed 4 answers from incorrect to correct and 2 from correct to incorrect. The difference was +6.7 percentage points (two-sided exact paired sign test, p = 0.688).

The second-report measure is a literal match of the gold answer or a listed alias. It can count a rejected candidate or miss a valid paraphrase. Critical-path output tokens count the longer reader output in the parallel system and both reader outputs in sequence in the handoff system. Both conditions count the shared plan and source report once toward their logical token use.

## Two questions that explain the tradeoff

Both teams improved on the *Night Rocker* question. The source reader identified David Hasselhoff. Given that report, the other reader found the character name *Snapper Foster* in its passages, and both final agents answered correctly. The parallel teams missed it.

The *Ray Donovan* question that motivated the experiment went differently. Qwen’s parallel reader found 12 episodes. The source reader also identified the series but said its own passages lacked an episode count. With that report in view, the other reader repeated the lack-of-evidence statement, and Qwen’s final answer changed from “12 episodes” to “Unknown.” Gemma also ended with “Unknown” after the handoff. The exact scorer gave “12 episodes” zero because the recorded answer is “12.” The benefit of exchanging prose depends on which parts of the incoming report the recipient uses.

As a descriptive check, a gold answer or alias appeared somewhere in Gemma’s labeled final answer on 12 parallel and 15 sequential questions. For Qwen the counts were 9 and 8. A literal mention can be incidental. Qwen’s two-answer exact-match increase is therefore sensitive to what counts as an answer.

## What changed

The initial setup gives each reader its own passages. Both reports go to the final agent. The follow-up additionally copies the full source-reader report into the other reader’s prompt, before its assigned passages. The final agent receives the two reports in the original reader-slot order. Both conditions use the original planner and answer prompts, passage assignment and order, sampling settings and role-specific budgets. The planner still sees the original description of two parallel readers. Only the second reader is informed of the handoff.

The source reader was chosen using the labeled first-hop passage. It occupied the first slot in 18 questions and the second in 12. This tests a correctly routed handoff. A deployed system would also need to choose the direction. There is one sampled answer per condition and 30 paired questions.

Gemma’s original parallel records, planner outputs and first-reader outputs are reused from the prior study. Qwen generated its own parallel records and reused its plan and first report in the sequential condition. Gemma used DeepInfra BF16 and Qwen used DeepInfra FP8. Both used temperature 1.0, top-p 0.95, top-k 64 and the pilot’s per-role seeds. All 180 Qwen calls requested non-thinking mode and reported zero reasoning tokens. [Qwen endpoint](https://openrouter.ai/qwen/qwen3-14b) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-14B)

All 120 model–question–condition records are present. The experiment made 240 new calls (60 Gemma and 180 Qwen). OpenRouter reported a total charge of $0.02241 across those calls. All completions returned normally.

One response had an empty answer field and no answer in prose. The primary exact-match column retains the original scores. [Format review](handoff_format_review.jsonl)

## Reproducing the comparison

Use the same pilot case file and Gemma baseline log. The runner takes the ledger Gemma tokenizer and the Qwen3-14B tokenizer pinned below. It reads the OpenRouter key from the environment or a hidden terminal prompt. Data, runner and tokenizer hashes are recorded in each output row. [Runner](../../scripts/run_qa_handoff.py) · [Pinned Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/tokenizer.json)

```sh
python scripts/run_qa_handoff.py --gemma-tokenizer /path/to/gemma3-tokenizer.json --qwen-tokenizer /path/to/qwen14-tokenizer.json --output /tmp/new-handoff.jsonl --resume
```
