# Does splitting consistently beat one agent taking notes?

On reference-equivalent answers, the single agent led in **12 of 12** individual seed comparisons. **0 of four model–allowance settings met the prespecified consistency criterion.**

The same 60 fresh MuSiQue questions were tested at all three seeds. Counts in the first table are correct out of 60. Every policy had a 7,168-token context per call and 14,000 tokens across its calls. [Design and scoring](README.md) · [Reviewed answers](answer_review.jsonl) · [Raw calls](runs/)

| Model | Note/report limit | Seed | Single with notes | Split | Split only correct | Single only correct | Strict exact single / split |
|---|---:|---:|---:|---:|---:|---:|---|
| Gemma 3 12B | 384 | 42 | 26 | 21 | 4 | 9 | 3 / 9 |
| Gemma 3 12B | 384 | 142 | 28 | 20 | 5 | 13 | 4 / 11 |
| Gemma 3 12B | 384 | 242 | 31 | 22 | 1 | 10 | 5 / 12 |
| Gemma 3 12B | 768 | 42 | 28 | 21 | 5 | 12 | 5 / 7 |
| Gemma 3 12B | 768 | 142 | 24 | 23 | 7 | 8 | 2 / 13 |
| Gemma 3 12B | 768 | 242 | 26 | 23 | 5 | 8 | 5 / 14 |
| Qwen3-14B | 384 | 42 | 33 | 18 | 0 | 15 | 22 / 12 |
| Qwen3-14B | 384 | 142 | 30 | 16 | 2 | 16 | 22 / 12 |
| Qwen3-14B | 384 | 242 | 32 | 19 | 3 | 16 | 23 / 13 |
| Qwen3-14B | 768 | 42 | 33 | 18 | 0 | 15 | 22 / 13 |
| Qwen3-14B | 768 | 142 | 30 | 18 | 3 | 15 | 20 / 12 |
| Qwen3-14B | 768 | 242 | 34 | 19 | 1 | 16 | 24 / 13 |

## Across seeds, paired by question

The difference is split accuracy minus single-agent accuracy in percentage points. The 95% intervals resample questions with all three seeds kept together. The exact sign-flip tests also keep each question's seeds together. The four adjusted p-values account for testing both note limits on both models.

| Model | Note limit | Single mean accuracy | Split mean accuracy | Difference (95% interval), pp | Seeds split led / tied / lost | Exact p | Holm p | Consistent split lead |
|---|---:|---:|---:|---:|---|---:|---:|---|
| Gemma 3 12B | 384 | 47.2% | 35.0% | -12.2 (-21.7, -3.3) | 0 / 0 / 3 | 0.0154 | 0.0307 | no |
| Gemma 3 12B | 768 | 43.3% | 37.2% | -6.1 (-15.0, +2.8) | 0 / 0 / 3 | 0.2249 | 0.2249 | no |
| Qwen3-14B | 384 | 52.8% | 29.4% | -23.3 (-32.8, -14.4) | 0 / 0 / 3 | <0.0001 | <0.0001 | no |
| Qwen3-14B | 768 | 53.9% | 30.6% | -23.3 (-32.2, -15.0) | 0 / 0 / 3 | <0.0001 | <0.0001 | no |

## Question-level repeatability and resource use

An always-exclusive win means that only that method was correct on the same question at all three seeds. Token counts are mean total inputs and outputs per question and run. Intermediate truncations include plans, notes and reader reports. Outputs are scored as received.

| Model | Note limit | Always-exclusive split / single questions | Mean tokens single / split | Strict exact single / split, out of 180 | Mean token F1 single / split | Intermediate truncations single / split | Final truncations single / split | Unaffordable final calls single / split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | 384 | 0 / 3 | 12,643 / 12,845 | 12 / 32 | 0.121 / 0.288 | 127 / 6 | 2 / 1 | 0 / 3 |
| Gemma 3 12B | 768 | 0 / 2 | 12,892 / 12,853 | 12 / 34 | 0.111 / 0.320 | 10 / 0 | 4 / 0 | 0 / 5 |
| Qwen3-14B | 384 | 0 / 5 | 12,515 / 12,696 | 67 / 37 | 0.498 / 0.284 | 26 / 1 | 0 / 0 | 0 / 1 |
| Qwen3-14B | 768 | 0 / 4 | 12,563 / 12,705 | 66 / 38 | 0.487 / 0.297 | 1 / 0 | 0 / 0 | 0 / 1 |

## The same questions across seeds and note allowances

For each model, these counts require the same policy to be the only correct one on a given question at all three seeds **and** at both note limits (six paired observations per question). They are descriptive counts on this fixed sample.

| Model | Always split only | Always single only | Other questions |
|---|---:|---:|---:|
| Gemma 3 12B | 0 | 1 | 59 |
| Qwen3-14B | 0 | 3 | 57 |

## Audit

The run contains all 360 question–model–seed combinations and 1,440 policy evaluations. The 4,320 logical calls used 3,679 distinct provider generations and 10 unaffordable stages. OpenRouter reported $1.5492 in charges. Every used call's provider token counts and remaining allowance were verified. Identical requests reused across note limits counted against each policy's own budget.

Answers were reviewed by one assistant against the supplied references with method, model, seed and allowance hidden. Strict exact match also requires the benchmark’s expected answer format. Three sampled decoding seeds provide limited evidence about other seeds, models or datasets.
