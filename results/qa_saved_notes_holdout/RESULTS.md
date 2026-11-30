# Using the single agent’s notes as the team handoff

All three methods are paired on question, model, seed, and reader ceiling. Accuracy uses the original reference-equivalence rubric. The paired 95% intervals resample all twelve settings together within each of the 60 questions. [Design and reproduction](README.md) · [New graded answers](answer_review.jsonl)

| Policy | Correct | Accuracy | Strict exact matches | Mean total tokens |
|---|---:|---:|---:|---:|
| Saved-notes team | 297/720 | 41.2% | 168 | 13,156 |
| Four-field team | 335/720 | 46.5% | 179 | 12,794 |
| Single with notes | 354/720 | 49.2% | 122 | 12,495 |

## Paired differences

| Saved-notes team minus comparator | Difference in percentage points (95% interval) | Saved-notes team only correct | Comparator only correct |
|---|---:|---:|---:|
| Four-field team | -5.3 (-10.6, +0.1) | 67 | 105 |
| Single with notes | -7.9 (-12.4, -3.8) | 38 | 95 |

The original five-point noninferiority criterion against the single agent was **not established**. The lower endpoint must exceed −5 percentage points.

## By model and reader ceiling

| Model | Ceiling | Saved-notes team / 180 | Four-field team / 180 | Single / 180 |
|---|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 81 | 76 | 91 |
| Gemma 3 12B | 768 | 63 | 77 | 93 |
| Qwen3-14B | 384 | 79 | 90 | 85 |
| Qwen3-14B | 768 | 74 | 92 | 85 |

| Model | Ceiling | Comparator | Difference in points (95% interval) | Holm-adjusted p |
|---|---:|---|---:|---:|
| Gemma 3 12B | 384 | Four-field team | +2.8 (-5.6, +11.1) | 0.7747 |
| Gemma 3 12B | 384 | Single with notes | -5.6 (-13.3, +1.1) | 0.6496 |
| Gemma 3 12B | 768 | Four-field team | -7.8 (-16.7, +1.1) | 0.6026 |
| Gemma 3 12B | 768 | Single with notes | -16.7 (-25.6, -8.3) | 0.0057 |
| Qwen3-14B | 384 | Four-field team | -6.1 (-13.9, +1.7) | 0.6496 |
| Qwen3-14B | 384 | Single with notes | -3.3 (-9.4, +2.2) | 0.7747 |
| Qwen3-14B | 768 | Four-field team | -10.0 (-17.8, -2.2) | 0.1633 |
| Qwen3-14B | 768 | Single with notes | -6.1 (-11.7, -0.6) | 0.3076 |

## By decoding seed

Counts are correct out of 60.

| Model | Ceiling | Seed | Saved-notes team | Four-field team | Single |
|---|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 42 | 29 | 27 | 29 |
| Gemma 3 12B | 384 | 142 | 26 | 20 | 30 |
| Gemma 3 12B | 384 | 242 | 26 | 29 | 32 |
| Gemma 3 12B | 768 | 42 | 24 | 30 | 33 |
| Gemma 3 12B | 768 | 142 | 21 | 23 | 29 |
| Gemma 3 12B | 768 | 242 | 18 | 24 | 31 |
| Qwen3-14B | 384 | 42 | 27 | 27 | 28 |
| Qwen3-14B | 384 | 142 | 26 | 31 | 30 |
| Qwen3-14B | 384 | 242 | 26 | 32 | 27 |
| Qwen3-14B | 768 | 42 | 25 | 31 | 27 |
| Qwen3-14B | 768 | 142 | 25 | 31 | 31 |
| Qwen3-14B | 768 | 242 | 24 | 30 | 27 |

## Previously matched outcomes

| Single agent | Four-field team | Saved-notes team correct | Saved-notes team wrong |
|---|---|---:|---:|
| Correct | Wrong | 50 | 49 |
| Wrong | Correct | 21 | 59 |
| Correct | Correct | 209 | 46 |
| Wrong | Wrong | 17 | 269 |

## Token and call audit

All 720 evaluations charged the exact matching paid-for plan and notes at their recorded token counts. There were 1,338 distinct new provider generations, costing $0.5608. The 7,168-token window and the 14,000-token total applied to each run. 81 final calls exceeded the available input budget. 8 final answers and 3 second-reader reports reached their output allowance.

The saved notes averaged 316.8 output tokens. The four-field handoffs averaged 120.5. The four-field team could not afford a final call in 1 of 720 settings. Within the 81 settings where the saved-notes team could not afford its final call, the four-field team was correct 27 times and the single agent was correct 33 times. Of the saved-notes team’s skipped final calls, 8 were at the 384-token ceiling and 73 at 768.

The intervention was selected after inspecting errors on these same 60 questions. Repeated seeds and ceilings do not add independent questions.
