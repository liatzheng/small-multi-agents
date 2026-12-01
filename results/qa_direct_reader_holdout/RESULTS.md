# Direct answers from the second reader

All three policies use the same 60 fresh MuSiQue questions and 12 settings per question. The direct reader sees the frozen team plan, saved first-half notes and the remaining ten passages. The single agent sees its saved notes and those same passages. [Protocol and reproduction](README.md) · [Graded answers](answer_review.jsonl)

| Policy | Correct / 720 | Accuracy | Strict exact matches | Mean total tokens |
|---|---:|---:|---:|---:|
| Direct reader | 393 | 54.58% | 212 | 12,685 |
| Second report only | 339 | 47.08% | 177 | 12,920 |
| Single with notes | 354 | 49.17% | 122 | 12,495 |

| Direct reader minus comparator | Difference in percentage points (paired 95% interval) | Direct only correct | Comparator only correct |
|---|---:|---:|---:|
| Second report only | +7.50 (+2.78, +12.64) | 87 | 33 |
| Single with notes | +5.42 (+2.36, +8.75) | 60 | 21 |

The prespecified five-point noninferiority criterion against the single agent was **met**. Intervals resample all 12 settings of each question together (20,000 draws). This follow-up uses questions previously examined in the handoff audits.

The direct reader recovered 53 of the 66 settings where the single agent had been right and the second-report-only team wrong.

## By model, first-half note ceiling and decoding seed

Each entry is correct out of 60.

| Model | Note ceiling | Seed | Direct reader | Second report only | Single with notes |
|---|---:|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 42 | 35 | 30 | 29 |
| Gemma 3 12B | 384 | 142 | 33 | 29 | 30 |
| Gemma 3 12B | 384 | 242 | 32 | 26 | 32 |
| Gemma 3 12B | 768 | 42 | 34 | 34 | 33 |
| Gemma 3 12B | 768 | 142 | 34 | 27 | 29 |
| Gemma 3 12B | 768 | 242 | 34 | 27 | 31 |
| Qwen3-14B | 384 | 42 | 33 | 28 | 28 |
| Qwen3-14B | 384 | 142 | 32 | 29 | 30 |
| Qwen3-14B | 384 | 242 | 31 | 27 | 27 |
| Qwen3-14B | 768 | 42 | 32 | 28 | 27 |
| Qwen3-14B | 768 | 142 | 32 | 26 | 31 |
| Qwen3-14B | 768 | 242 | 31 | 28 | 27 |

## Token accounting

Across 720 settings the direct policy skipped 0 answer calls. In 2 settings the remaining window or total budget reduced the 128-token output allowance. The answer reached its output ceiling in 6 settings. The provider recorded 684 distinct direct-answer generations costing $0.3679. Logical token totals charge the frozen plan and notes plus the direct answer on every evaluation.
