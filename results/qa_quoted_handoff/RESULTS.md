# Does the new handoff beat either baseline?

The new team scored **348/720** on reference-equivalent answers. The old team scored **238/720** and the single agent with notes scored **355/720**. The new team led the old team in **12/12** seed comparisons. It met the consistency criterion against the single agent in **0/4** model–allowance settings.

Correct answers use the original reference-equivalence rubric. All three policies faced the same question, model, seed, and token caps in each comparison. [Design and reproduction](README.md) · [New answer grades](answer_review.jsonl)

| Model | Reader limit | New / 180 | Old split / 180 | Single / 180 |
|---|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 78 | 63 | 85 |
| Gemma 3 12B | 768 | 82 | 67 | 78 |
| Qwen3-14B | 384 | 97 | 53 | 95 |
| Qwen3-14B | 768 | 91 | 55 | 97 |

## Paired differences across seeds

Accuracy differences and 95% bootstrap intervals are in percentage points. Questions are resampled with their three seeds together. Paired wins and losses count settings in which only one policy was correct. The Holm adjustment covers all eight contrasts.

| Model | Limit | Comparator | New minus comparator (95% interval) | Paired wins / losses | Seeds led / tied / lost | Raw p | Holm p | Consistent lead |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Gemma 3 12B | 384 | Old split | +8.3 (+0.0, +17.2) | 28 / 13 | 3 / 0 / 0 | 0.0816 | 0.4597 | no |
| Gemma 3 12B | 384 | Single with notes | -3.9 (-15.0, +6.7) | 23 / 30 | 0 / 1 / 2 | 0.5521 | 1.0000 | no |
| Gemma 3 12B | 768 | Old split | +8.3 (+0.0, +16.7) | 29 / 14 | 3 / 0 / 0 | 0.0766 | 0.4597 | no |
| Gemma 3 12B | 768 | Single with notes | +2.2 (-8.3, +12.8) | 27 / 23 | 2 / 0 / 1 | 0.7629 | 1.0000 | no |
| Qwen3-14B | 384 | Old split | +24.4 (+15.6, +33.9) | 50 / 6 | 3 / 0 / 0 | <0.0001 | <0.0001 | yes |
| Qwen3-14B | 384 | Single with notes | +1.1 (-8.3, +10.6) | 20 / 18 | 1 / 1 / 1 | 0.9126 | 1.0000 | no |
| Qwen3-14B | 768 | Old split | +20.0 (+11.1, +29.4) | 44 / 8 | 3 / 0 / 0 | 0.0001 | 0.0008 | yes |
| Qwen3-14B | 768 | Single with notes | -3.3 (-13.3, +6.7) | 18 / 24 | 1 / 0 / 2 | 0.5958 | 1.0000 | no |

## Per-seed results

Each cell gives the number correct on the same 60 questions.

| Model | Limit | Seed | New handoff | Old split | Single with notes |
|---|---:|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 42 | 26 | 21 | 26 |
| Gemma 3 12B | 384 | 142 | 23 | 20 | 28 |
| Gemma 3 12B | 384 | 242 | 29 | 22 | 31 |
| Gemma 3 12B | 768 | 42 | 29 | 21 | 28 |
| Gemma 3 12B | 768 | 142 | 29 | 23 | 24 |
| Gemma 3 12B | 768 | 242 | 24 | 23 | 26 |
| Qwen3-14B | 384 | 42 | 32 | 18 | 33 |
| Qwen3-14B | 384 | 142 | 33 | 16 | 30 |
| Qwen3-14B | 384 | 242 | 32 | 19 | 32 |
| Qwen3-14B | 768 | 42 | 31 | 18 | 33 |
| Qwen3-14B | 768 | 142 | 31 | 18 | 30 |
| Qwen3-14B | 768 | 242 | 29 | 19 | 34 |

## Previously audited losses

| Single-agent outcome | Old team outcome | New team correct | New team wrong |
|---|---|---:|---:|
| Correct | Wrong | 86 | 67 |
| Wrong | Correct | 23 | 13 |
| Correct | Correct | 174 | 28 |
| Wrong | Wrong | 65 | 264 |

## Budget and format checks

All 720 new evaluations used the original 7,168-token window and 14,000-token total cap. The provider returned 2,103 fresh generations at a recorded cost of $1.1944. The 360 original plans counted toward the token budget each time they were reused. The new team skipped the final call for budget reasons in 1 of 720 evaluations. There were 0 truncated final responses and 2 truncated intermediate responses.

The first reader produced four nonempty labeled fields in 720/720 evaluations. In 475/720, the entire quote field matched a contiguous span of the cited first-batch passage after normalizing whitespace and typographic quotation marks. This text check does not establish that the quote supports the claim.

| Policy | Reference-equivalent / 720 | Strict exact / 720 | Mean tokens per evaluation |
|---|---:|---:|---:|
| New handoff | 348 | 216 | 12,937 |
| Old split | 238 | 141 | 12,775 |
| Single with notes | 355 | 157 | 12,653 |

The same 60 questions recur across settings. The handoff was designed after inspecting earlier errors on this cohort. A fresh cohort would be needed to estimate how well this change generalizes.
