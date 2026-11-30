# Reading longer documents twice versus splitting them between readers

The split team led on answer equivalence in **0 of the four new settings**. Counts below use the same 30 questions for each comparison.

For each MuSiQue question, both methods saw the same 20 documents. In the team, the reader assigned the labeled first hop sends its report to the other reader before a final model call combines both reports. The single model gets the complete set of documents on both passes and can revise its first answer. [Methods and sources](README.md) · [Raw outputs](runs.jsonl) · [Scored answers](answer_review.jsonl)

| Model | Input tokens per full reading, mean | Reread, equivalent | Split, equivalent | Reread, strict exact | Split, strict exact | Reread / split answer token F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 12B | ~2,600 (original) | 17 | 17 | 6 | 10 | See original report |
| Gemma 3 12B | 6,027 | 15 | 13 | 1 | 7 | 0.033 / 0.355 |
| Gemma 3 12B | 11,874 | 14 | 13 | 1 | 6 | 0.033 / 0.353 |
| Qwen3-14B | ~2,600 (original) | 17 | 8 | 14 | 7 | See original report |
| Qwen3-14B | 6,100 | 13 | 7 | 11 | 5 | 0.421 / 0.215 |
| Qwen3-14B | 12,053 | 13 | 7 | 13 | 5 | 0.463 / 0.200 |

## Matched outcomes at the new lengths

| Model | Length | Split alone correct | Reread alone correct | Same outcome | Paired exact p | Holm-adjusted p | Mean total tokens, reread / split | Mean output tokens, reread / split |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gemma-3-12b-it | medium | 3 | 5 | 22 | 0.727 | 1.000 | 12,198 / 7,089 | 77 / 329 |
| gemma-3-12b-it | long | 6 | 7 | 17 | 1.000 | 1.000 | 23,887 / 12,992 | 73 / 357 |
| qwen3-14b | medium | 2 | 8 | 20 | 0.109 | 0.438 | 12,280 / 6,792 | 35 / 178 |
| qwen3-14b | long | 3 | 9 | 18 | 0.146 | 0.438 | 24,184 / 12,780 | 34 / 194 |

## What changed the outcome on individual questions

Two examples from the longest Gemma setting show why totals alone can hide important differences.

- On Venice’s 2018 population, the single agent said the population was unavailable. One split reader identified Venice, and the other found the exact figure of 260,897 in document D20. The final answer retained that figure (question `2hop__81268_85407`).
- On the last year of Acornsoft, both split readers reported 1985, when the parent company left games publishing. The reread gave January 1986, when Acornsoft ceased operating separately, matching document D01 and the reference (question `2hop__151455_120171`).

## Why the scoring measures differ

Gemma's reread produced no extractable labeled answer on 27/30 medium and 28/30 long questions. Strict exact match and benchmark token F1 score those empty predictions as zero. The equivalence review scores the answer expressed in the reply, including a reply in sentence form. The split team performed better on strict exact match for Gemma at both lengths. Qwen favored the reread on both metrics at both lengths.

## Run checks and scope

All 240 evaluations are present. The two models made 600 new calls, plus reuse of question-only plans from the original experiment. Actual reported charges totaled $0.3274. Of the new calls, 600 returned the ordinary stop signal and 0 reached their output limit. Both reads were charged to the 32,000-token total cap, and every logical condition stayed within it.

The two new settings use the same question groups as the original experiment. The exact paired tests compare the two methods on each question and adjust for testing four settings. Answer equivalence was reviewed by one assistant with model, method, and length masked. It counts clear paraphrases of the published references. A known question asks for a country while its reference names a county. An answer can be reasonable and still miss the benchmark reference. All 600 original benchmark passages are preserved verbatim. Of those passages, 547 gained text at medium length and 564 at long length. The medium text appears verbatim inside each long document. Comparisons across lengths also reflect added facts and distractors in the source articles. The experiment tests the specified routing and reading strategies, with one generation per setting. [Original short comparison](../qa_pilot/REREAD_RESULTS.md)
