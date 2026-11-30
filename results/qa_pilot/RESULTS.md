# Two-hop QA pilot results

Gemma 3 12B answered 30 MuSiQue and 30 HotpotQA questions under eight conditions. Each team had two readers. The planned team wrote its own instructions. The guided team received the two supporting passage IDs and hints for extracting the relevant facts. The primary comparison places the two clues with different readers. [Protocol](README.md) · [Model outputs](gemma12b.jsonl) · [Questions and gold labels](cases.jsonl)

**The guided team answered four more MuSiQue questions and tied the self-planned team on HotpotQA when the clues were split.** Supplying only the second supporting passage gave one agent 15/30 exact answers on MuSiQue and 17/30 on HotpotQA. Across the 28 questions missed by all three shortcut controls, guidance produced one exact answer and the self-planned team produced zero. This pilot gives little evidence of a reliable advantage from combining separately held clues.

The single agent often wrote its answer in prose. Reviewing those responses raised its full-context score from 2 to 10 on MuSiQue and from 4 to 14 on HotpotQA. Both split-team scores stayed the same. The two score columns below preserve that distinction.

## MuSiQue

| Condition | Exact answers | Exact after format review | Answer F1 | First clue in reader report | Passage citation F1 | Mean tokens used | Mean sequential output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single agent, all passages | 2/30 | 10/30 | 0.15 | — | 0.56 | 2,644 | 39 |
| Leader writes plan, clues split | 7/30 | 7/30 | 0.37 | 28/30 | 0.48 | 3,536 | 238 |
| Given guidance, clues split | 11/30 | 11/30 | 0.46 | 30/30 | 0.63 | 3,622 | 225 |
| Leader writes plan, clues together | 7/30 | 7/30 | 0.41 | 26/30 | 0.60 | 3,497 | 234 |
| Given guidance, clues together | 11/30 | 11/30 | 0.51 | 29/30 | 0.66 | 3,566 | 205 |
| Question alone | 2/30 | 2/30 | 0.08 | — | 0.00 | 111 | 31 |
| First supporting passage alone | 0/30 | 0/30 | 0.04 | — | 0.29 | 248 | 30 |
| Second supporting passage alone | 15/30 | 15/30 | 0.71 | — | 0.64 | 273 | 32 |

With clues split, 5 questions were answered exactly only with guidance and 1 only with the leader's plan. The paired difference was +13.3 percentage points (two-sided exact paired sign test, p = 0.219). The first reader included the clue only with guidance on 2 questions and only with the leader's instructions on 0.

All three shortcut controls missed 15 of the 30 questions. On those questions, the full-context single agent scored 0/15, the split team with its own plan scored 0/15, and the guided split team scored 1/15. These subsets depend on a single sampled answer per control.

After recovering answers written in prose, all three controls missed 15 questions. On this subset, full-context single, planned split and guided split scored 0/15, 0/15 and 1/15, respectively.

## HotpotQA

| Condition | Exact answers | Exact after format review | Answer F1 | First clue in reader report | Passage citation F1 | Mean tokens used | Mean sequential output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single agent, all passages | 4/30 | 14/30 | 0.20 | — | 0.69 | 1,585 | 34 |
| Leader writes plan, clues split | 6/30 | 6/30 | 0.52 | 21/30 | 0.64 | 2,350 | 192 |
| Given guidance, clues split | 6/30 | 6/30 | 0.46 | 26/30 | 0.72 | 2,374 | 164 |
| Leader writes plan, clues together | 5/30 | 5/30 | 0.44 | 25/30 | 0.66 | 2,349 | 197 |
| Given guidance, clues together | 14/30 | 15/30 | 0.67 | 29/30 | 0.70 | 2,364 | 162 |
| Question alone | 4/30 | 4/30 | 0.15 | — | 0.00 | 115 | 32 |
| First supporting passage alone | 4/30 | 5/30 | 0.25 | — | 0.49 | 236 | 33 |
| Second supporting passage alone | 17/30 | 17/30 | 0.77 | — | 0.67 | 240 | 27 |

With clues split, 4 questions were answered exactly only with guidance and 4 only with the leader's plan. The paired difference was +0.0 percentage points (two-sided exact paired sign test, p = 1.000). The first reader included the clue only with guidance on 6 questions and only with the leader's instructions on 1.

All three shortcut controls missed 13 of the 30 questions. On those questions, the full-context single agent scored 0/13, the split team with its own plan scored 0/13, and the guided split team scored 0/13. These subsets depend on a single sampled answer per control.

After recovering answers written in prose, all three controls missed 13 questions. On this subset, full-context single, planned split and guided split scored 2/13, 0/13 and 0/13, respectively.

## A reader handoff in the logs

One MuSiQue question asks for the number of season-five episodes of the series that includes *The Bag or the Bat*. With the clues split and a model-written plan, the first reader correctly reported *Ray Donovan*. The second reader focused on *Babylon 5* and supplied no count. The final agent said the number was unavailable. With supplied passage IDs and extraction hints, the second report included the correct series and its 12 episodes alongside an incorrect *Babylon 5* inference. The final agent recovered 12. The readers worked in parallel in both conditions. Seeing a bridge in one report does not establish that the other reader used it. Study ID `2hop__619265_45326`.

## Scoring and run checks

The run contains 480 distinct question–condition pairs and 1,080 calls to DeepInfra. OpenRouter reported 792,600 input and 80,735 output tokens. The estimated inference charge at standard DeepInfra rates is $0.0517. Actual billing may differ. [OpenRouter pricing](https://openrouter.ai/google/gemma-3-12b-it)

58 of 480 outputs missed at least one requested final-format field. The exact-answer scorer reads the labeled answer line and accepts the dataset's recorded aliases. A missing answer line receives zero even when the model writes an answer in prose. Stop reasons across all calls were stop (1,080).

The separate format review covers all 58 outputs with no labeled answer. The assistant extracted a short answer from each response before scoring those spans against recorded aliases. Ambiguous or unanswered questions received an empty span. The review used the question and response text with system and gold labels hidden in the review list. This is a single-reviewer sensitivity analysis. [Extracted spans](answer_format_review.jsonl)

The clue measure checks the first-hop reader's written report for the intermediate name. It can miss aliases and count a name used incorrectly. The guided condition supplies both routing and extraction hints, so its effect cannot be attributed solely to the wording of the instructions. HotpotQA was filtered for explicit links between passages. Each dataset contains 30 distinct questions with one generation per condition.
