# Reading with a 7,168-token context window

All methods had 14,000 tokens per question across calls. Scores count reference-equivalent answers out of 30 matched MuSiQue questions per model. [Methods](README.md) · [Answers by question](answer_review.jsonl) · [Call receipts](runs/)

| Model | Policy | Correct | Strict exact | Answer token F1 | Mean total tokens | Mean documents seen | Both supporting docs seen |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | Single, one window | 11 | 1 | 0.050 | 6,978 | 11.7 | 20/30 |
| Gemma 3 12B | Single, two windows | 9 | 0 | 0.000 | 12,734 | 20.0 | 30/30 |
| Gemma 3 12B | Split team | 13 | 6 | 0.382 | 12,982 | 20.0 | 30/30 |
| Qwen3-14B | Single, one window | 10 | 9 | 0.338 | 6,962 | 11.5 | 20/30 |
| Qwen3-14B | Single, two windows | 14 | 11 | 0.409 | 12,518 | 20.0 | 30/30 |
| Qwen3-14B | Split team | 7 | 5 | 0.200 | 12,783 | 20.0 | 30/30 |

## Paired comparisons

| Model | Single-agent comparator | Team alone correct | Single alone correct | Same outcome | Paired p | Holm-adjusted p |
|---|---|---:|---:|---:|---:|---:|
| Gemma 3 12B | Single, one window | 10 | 8 | 12 | 0.815 | descriptive |
| Gemma 3 12B | Single, two windows | 7 | 3 | 20 | 0.344 | 0.344 |
| Qwen3-14B | Single, one window | 3 | 6 | 21 | 0.508 | descriptive |
| Qwen3-14B | Single, two windows | 2 | 9 | 19 | 0.065 | 0.131 |

## Run checks

All 60 model–question pairs completed. A full 20-document prompt required 11,632–12,107 input tokens. The largest split-reader call reserved 6,685 tokens including maximum output. The scorer verified both limits and metered usage on all 420 calls. 398 stopped normally and 22 reached their output limit. The 180 fresh calls cost $0.1018. The 240 exact team replays incurred no new charge and counted in full against the team’s token allowance.

## Gemma follow-up with longer notes

In the primary run Gemma hit the 384-token self-note limit on 22/30 questions. All final answers finished normally. We repeated both Gemma policies with 768 tokens available for notes and reader reports. This comparison was added after inspecting the first run.

| Policy | Correct | Strict exact | Mean tokens | Notes or reports at their output limit |
|---|---:|---:|---:|---:|
| Single, two windows | 13 | 2 | 12,910 | 1 |
| Split team | 10 | 4 | 12,931 | 0 |

The team alone answered 2 correctly and the single agent alone answered 5 correctly (two-sided paired p = 0.453). The follow-up used 135 fresh calls and 45 exact replays. Its additional charge was $0.0403. Both methods had the original 7,168-token window and 14,000-token total allowance. [Follow-up call logs](notes768/)

1 follow-up final answer reached its output limit. Changing an output allowance can change the sampled result even when a response stops early. With one sample per question, this follow-up cannot isolate the contribution of extra note space from sampling variation.
