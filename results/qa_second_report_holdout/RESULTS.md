# Sending only the second reader’s report to the final answerer

The plan, first-half notes and second reader’s full report were frozen within each matched setting. All three stages were charged at their original token counts. The new final saw the same question and the second reader’s report. [Protocol and reproduction](README.md) · [New graded answers](answer_review.jsonl)

| Final-answer policy | Correct / 720 | Accuracy | Strict exact / 720 | Mean total tokens |
|---|---:|---:|---:|---:|
| Second report only | 339 | 47.08% | 177 | 12,920 |
| Saved notes and second report | 297 | 41.25% | 168 | 13,156 |
| Four-field team | 335 | 46.53% | 179 | 12,794 |
| Single agent with notes | 354 | 49.17% | 122 | 12,495 |

## Paired accuracy differences

Intervals are two-sided 95% bootstrap intervals over the 60 questions. Each resampled question retains all 12 settings.

| Second report only minus comparator | Difference, percentage points (95% interval) | New only correct | Comparator only correct |
|---|---:|---:|---:|
| Saved notes and second report | +5.83 (+3.47, +8.61) | 47 | 5 |
| Four-field team | +0.56 (-4.44, +5.69) | 78 | 74 |
| Single agent with notes | -2.08 (-6.53, +2.36) | 51 | 66 |

Under the original five-percentage-point noninferiority margin, the criterion against the single agent was **not established**.

## Where the change in accuracy came from

| Could the final call fit? | Settings | Second report only correct | Both reports correct | Single agent correct | Net change from both reports |
|---|---:|---:|---:|---:|---:|
| Newly affordable | 63 | 29 | 0 | 29 | +29 |
| Affordable with either prompt | 639 | 310 | 297 | 321 | +13 |
| Skipped with either prompt | 18 | 0 | 0 | 4 | +0 |

## Reader ceilings and final calls

| Model | Reader ceiling | Both reports skipped | Second report only skipped | New correct / 180 | Both reports correct / 180 | Single correct / 180 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 7 | 0 | 85 | 81 | 91 |
| Gemma 3 12B | 768 | 63 | 14 | 88 | 63 | 93 |
| Qwen3-14B | 384 | 1 | 0 | 84 | 79 | 85 |
| Qwen3-14B | 768 | 10 | 4 | 82 | 74 | 85 |

## By decoding seed

Each accuracy cell gives the number correct out of 60.

| Model | Ceiling | Seed | Second report only | Both reports | Four-field team | Single agent |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 42 | 30 | 29 | 27 | 29 |
| Gemma 3 12B | 384 | 142 | 29 | 26 | 20 | 30 |
| Gemma 3 12B | 384 | 242 | 26 | 26 | 29 | 32 |
| Gemma 3 12B | 768 | 42 | 34 | 24 | 30 | 33 |
| Gemma 3 12B | 768 | 142 | 27 | 21 | 23 | 29 |
| Gemma 3 12B | 768 | 242 | 27 | 18 | 24 | 31 |
| Qwen3-14B | 384 | 42 | 28 | 27 | 27 | 28 |
| Qwen3-14B | 384 | 142 | 29 | 26 | 31 | 30 |
| Qwen3-14B | 384 | 242 | 27 | 26 | 32 | 27 |
| Qwen3-14B | 768 | 42 | 28 | 25 | 31 | 27 |
| Qwen3-14B | 768 | 142 | 26 | 25 | 31 | 31 |
| Qwen3-14B | 768 | 242 | 28 | 24 | 30 | 27 |

## Verification

Final skips fell from 81 to 18 across 720 evaluations. The new final reached its output limit in 0 evaluations. Identical requests within a model–question–seed pair could reuse a generation. The provider charged $0.0157 for 676 distinct final generations. The full logical budget was charged even for a cached response.

The intervention was motivated by earlier results on this cohort. The paired intervals describe variation across these 60 questions.
