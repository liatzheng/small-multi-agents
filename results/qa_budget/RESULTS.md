# Does splitting win when a second full reading exceeds the budget?

With three caps too small for a second full read, splitting scored higher than selective rereading in **1 of six** model–budget comparisons. The same split calls fit under every cap. The scores that change across budgets are the single agent’s revisions.

All scores count correct answers out of the same 30 questions. Each budget includes every model input and output. The single agent with selective rereading always gets one full pass and a chance to revise with whatever evidence still fits. The full-reads-only control returns the first draft when two complete passes would exceed the cap. [Protocol](README.md) · [Scored responses](answer_review.jsonl) · [Model call logs](runs/)

| Model | Budget | First draft | Full reads only | Selective reread | Split | Split alone correct¹ | Selective reread alone correct¹ | Paired p | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | 14,000 | 9 | 9 | 14 | 13 | 5 | 6 | 1.000 | 1.000 |
| Gemma 3 12B | 18,000 | 9 | 9 | 14 | 13 | 5 | 6 | 1.000 | 1.000 |
| Gemma 3 12B | 22,000 | 9 | 9 | 12 | 13 | 8 | 7 | 1.000 | 1.000 |
| Gemma 3 12B | 26,000 | 9 | 11 | 11 | 13 | 9 | 7 | 0.804 | control |
| Qwen3-14B | 14,000 | 12 | 12 | 11 | 7 | 4 | 8 | 0.388 | 1.000 |
| Qwen3-14B | 18,000 | 12 | 12 | 12 | 7 | 3 | 8 | 0.227 | 1.000 |
| Qwen3-14B | 22,000 | 12 | 12 | 13 | 7 | 3 | 9 | 0.146 | 0.876 |
| Qwen3-14B | 26,000 | 12 | 13 | 13 | 7 | 3 | 9 | 0.146 | control |

¹ The paired counts compare split readers with selective rereading. Their sum is the number of questions where the two policies differed in correctness. The six tight-budget conditions share cases, and identical calls are reused across caps. The 26,000-token row is a control, excluded from the multiplicity adjustment.

## Coverage and usage

| Model | Budget | Mean docs reread of 20 | Full rereads | Both supporting docs reread | Mean tokens, single / split | Strict exact, single / split | Answer token F1, single / split |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | 14,000 | 3.7 | 0/30 | 13/30 | 13,825 / 12,982 | 1 / 6 | 0.033 / 0.382 |
| Gemma 3 12B | 18,000 | 9.8 | 0/30 | 25/30 | 17,822 / 12,982 | 0 / 6 | 0.017 / 0.382 |
| Gemma 3 12B | 22,000 | 16.2 | 0/30 | 29/30 | 21,755 / 12,982 | 0 / 6 | 0.017 / 0.382 |
| Gemma 3 12B | 26,000 | 20.0 | 30/30 | 30/30 | 23,886 / 12,982 | 0 / 6 | 0.017 / 0.382 |
| Qwen3-14B | 14,000 | 3.5 | 0/30 | 10/30 | 13,806 / 12,783 | 11 / 5 | 0.391 / 0.200 |
| Qwen3-14B | 18,000 | 9.6 | 0/30 | 23/30 | 17,794 / 12,783 | 12 / 5 | 0.424 / 0.200 |
| Qwen3-14B | 22,000 | 16.0 | 0/30 | 27/30 | 21,766 / 12,783 | 13 / 5 | 0.463 / 0.200 |
| Qwen3-14B | 26,000 | 20.0 | 30/30 | 30/30 | 24,183 / 12,783 | 13 / 5 | 0.463 / 0.200 |

## Run checks

All 240 model–question–budget combinations completed. There were 540 unique model calls. 540 stopped normally, 0 reached their generation limit, and 0 staged prompts were skipped for insufficient input allowance. The actual OpenRouter charges totaled $0.2841. Every call’s prompt matched its provider-reported input count. The scorer verified the maximum generation length from the remaining budget and charged shared calls to every scenario that used them.
