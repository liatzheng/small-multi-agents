# Fresh 60-question handoff replication

On the fresh cohort the new handoff's accuracy difference was **+14.0 percentage points against the old team** and **-2.6 points against the single agent taking notes**. The overall comparison below tests the preselected five-point margin for keeping up with the single agent.

Primary scores count answers equivalent to the supplied reference. Each policy had 720 evaluations on 60 held-out MuSiQue questions. Pooled intervals resample whole questions with all twelve settings kept together. [Design and reproduction](README.md) · [Reviewed answers](answer_review.jsonl)

| Policy | Reference-equivalent | Accuracy | Strict exact | Mean tokens used |
|---|---:|---:|---:|---:|
| New handoff | 335/720 | 46.5% | 179/720 | 12,794 |
| Old split team | 234/720 | 32.5% | 104/720 | 12,604 |
| Single with notes | 354/720 | 49.2% | 122/720 | 12,495 |

## Overall paired comparisons

| Comparator | New minus comparator, percentage points (95% interval) | New only correct | Comparator only correct | Prespecified criterion |
|---|---:|---:|---:|---|
| Old split team | +14.0 (+7.6, +20.6) | 147 | 46 | superiority, met |
| Single with notes | -2.6 (-8.6, +3.2) | 80 | 99 | within 5 points, not established |

## Per-model comparisons

Each condition has 180 evaluations. Intervals retain the three seeds for each question. The adjusted p-values use two-sided question-level sign flips with Holm correction over eight contrasts. A consistent lead requires an adjusted p-value below 0.05 and a lead on every seed.

| Model | Ceiling | New | Old | Single |
|---|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 76 | 64 | 91 |
| Gemma 3 12B | 768 | 77 | 70 | 93 |
| Qwen3-14B | 384 | 90 | 49 | 85 |
| Qwen3-14B | 768 | 92 | 51 | 85 |

| Model | Ceiling | Comparator | Difference, pp (95% interval) | Wins / losses | Seeds led / tied / lost | Raw p | Holm p | Consistent lead |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Gemma 3 12B | 384 | Old split team | +6.7 (-3.3, +16.7) | 31 / 19 | 2 / 1 / 0 | 0.2451 | 0.9805 | no |
| Gemma 3 12B | 384 | Single with notes | -8.3 (-16.7, +0.0) | 14 / 29 | 0 / 0 / 3 | 0.0718 | 0.3592 | no |
| Gemma 3 12B | 768 | Old split team | +3.9 (-5.0, +13.3) | 27 / 20 | 2 / 1 / 0 | 0.4883 | 1.0000 | no |
| Gemma 3 12B | 768 | Single with notes | -8.9 (-17.2, -0.6) | 14 / 30 | 0 / 0 / 3 | 0.0592 | 0.3551 | no |
| Qwen3-14B | 384 | Old split team | +22.8 (+14.4, +31.7) | 46 / 5 | 3 / 0 / 0 | <0.0001 | <0.0001 | yes |
| Qwen3-14B | 384 | Single with notes | +2.8 (-7.2, +12.8) | 25 / 20 | 2 / 0 / 1 | 0.6648 | 1.0000 | no |
| Qwen3-14B | 768 | Old split team | +22.8 (+15.0, +30.6) | 43 / 2 | 3 / 0 / 0 | <0.0001 | <0.0001 | yes |
| Qwen3-14B | 768 | Single with notes | +3.9 (-5.6, +13.3) | 27 / 20 | 2 / 1 / 0 | 0.5010 | 1.0000 | no |

## By decoding seed

Counts are correct out of 60.

| Model | Ceiling | Seed | New | Old | Single |
|---|---:|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 42 | 27 | 23 | 29 |
| Gemma 3 12B | 384 | 142 | 20 | 20 | 30 |
| Gemma 3 12B | 384 | 242 | 29 | 21 | 32 |
| Gemma 3 12B | 768 | 42 | 30 | 24 | 33 |
| Gemma 3 12B | 768 | 142 | 23 | 23 | 29 |
| Gemma 3 12B | 768 | 242 | 24 | 23 | 31 |
| Qwen3-14B | 384 | 42 | 27 | 14 | 28 |
| Qwen3-14B | 384 | 142 | 31 | 17 | 30 |
| Qwen3-14B | 384 | 242 | 32 | 18 | 27 |
| Qwen3-14B | 768 | 42 | 31 | 15 | 27 |
| Qwen3-14B | 768 | 142 | 31 | 19 | 31 |
| Qwen3-14B | 768 | 242 | 30 | 17 | 27 |

## Run audit

The two baseline policies used 3,831 distinct provider generations. The new handoff used 2,081 additional generations, reusing the paired original plans and charging their tokens to its own budget. Total recorded cost was $2.4921. Every policy evaluation was checked against its 7,168-token per-call window and 14,000-token total cap.

| Policy | Unaffordable final calls | Truncated final answers |
|---|---:|---:|
| New handoff | 1 | 0 |
| Old split team | 4 | 1 |
| Single with notes | 0 | 1 |

The requested four nonempty fields were detected in 719/720 handoffs. In 493/720, the full quote field matched a contiguous span of the cited first-batch text under the previous whitespace and quotation-mark normalization.
