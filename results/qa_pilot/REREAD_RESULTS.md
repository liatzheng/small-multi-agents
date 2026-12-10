# Single-agent rereading control

The same 30 MuSiQue questions were evaluated with both models. A single agent first answered with all 20 passages. The second call received its full draft and the same passages in the same order, with an instruction to verify and retain or revise its answer. The split-reader team used four calls (plan, two readers and final answer). The second reader saw the first report, and the final call saw both reports. Each condition used the same per-question ceiling of 32,000 input plus output tokens.

**The split team showed no consistent answer-quality advantage over a single agent reading twice.** On the reference-equivalence review, both methods scored 17/30 for Gemma. Qwen scored 17/30 reading twice and 8/30 with the team. Qwen already scored 16/30 reading once. On strict exact match, the reread trailed the Gemma team and beat the Qwen team. A full-context reread used more input tokens, while generating fewer sequential output tokens.

| Model | Method | Strict exact | Benchmark token F1 | Equivalent answer | Mean total tokens | Mean sequential output tokens |
|---|---|---:|---:|---:|---:|---:|
| Gemma 3 12B | One read | 2/30 | 0.151 | 15/30 | 2,644 | 39 |
| Gemma 3 12B | Two reads, with draft | 6/30 | 0.264 | 17/30 | 5,359 | 80 |
| Gemma 3 12B | Split readers, handoff | 10/30 | 0.457 | 17/30 | 3,584 | 297 |
| Qwen3-14B | One read | 12/30 | 0.496 | 16/30 | 2,655 | 19 |
| Qwen3-14B | Two reads, with draft | 14/30 | 0.535 | 17/30 | 5,356 | 38 |
| Qwen3-14B | Split readers, handoff | 7/30 | 0.262 | 8/30 | 3,341 | 188 |

## Paired outcomes

- Gemma 3 12B, reread vs one read. Under the answer-equivalence review, the reread wins 3 and loses 1 of the matched questions. Under strict exact match, it wins 4 and loses 0.
- Gemma 3 12B, reread vs handoff. Under the answer-equivalence review, the reread wins 4 and loses 4 of the matched questions. Under strict exact match, it wins 2 and loses 6.
- Qwen3-14B, reread vs one read. Under the answer-equivalence review, the reread wins 1 and loses 0 of the matched questions. Under strict exact match, it wins 2 and loses 0.
- Qwen3-14B, reread vs handoff. Under the answer-equivalence review, the reread wins 10 and loses 1 of the matched questions. Under strict exact match, it wins 9 and loses 2.

## Scoring and scope

This equivalence review was broader than the initial pilot’s format check. It also accepts clear answers inside a labeled sentence and equivalent expressions such as “January 1, 1986” for “1 January 1986.” The earlier format check extracted missing answer lines and still required an exact match afterward. Fifteen of Gemma’s 30 rereads lacked a labeled answer. The dataset also contains an apparent annotation issue. One question asks for a country while its references name Maricopa County. All methods were scored against the supplied references.

Strict exact and token F1 use the original extractor and reference aliases. Because the single models often answered in free prose or added units to a correct answer, the additional review evaluated the substantive answer for all three conditions. Normalized exact answers were accepted. Remaining distinct answers were reviewed against the question and listed references with model and method hidden in the review list. Clear paraphrases, equivalent units, and additional noncontradictory context were accepted. Competing or missing answers and incorrect specificity were rejected. This is a single assistant review, supplementary to the prespecified benchmark scorer. [Answer review](reread_review.jsonl)

Sampling, provider, model mode and per-role seeds match the previous experiments. Gemma’s 30 initial responses were reused exactly. Qwen’s first responses and both models’ second responses were newly generated. The second call received the unused portion of the common token cap. All original passages appeared in both calls, and neither call was given the supporting passage IDs or gold answer. The handoff comparison uses the original direction chosen from the labeled first-hop passage.

OpenRouter reported a total of $0.02361 for the 90 new model calls. All completed with the usual stop signal. The token-use columns include both reads for the rereading arm, including replayed Gemma first passes. [Rereading log](reread.jsonl) · [Handoff log](handoff.jsonl) · [Runner](../../scripts/run_qa_reread.py)
