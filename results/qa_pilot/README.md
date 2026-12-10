# Can a leader tell readers which clue to pass on?

On two-hop reading questions, compare a team that writes its own instructions with a team given the locations and roles of the two supporting passages. The primary comparison is the paired change in answer exact match and intermediate-clue reporting on MuSiQue when the clues are held by different readers. HotpotQA supplies a separate secondary check. Report each dataset separately.

## Questions and attribution

`cases.jsonl` contains 30 MuSiQue-Ans development questions and 30 HotpotQA distractor development questions. The preparation seed is 2823. The sampler sorts eligible IDs before sampling, shuffles passage IDs independently of the answers, and records both reader assignments. Raw inputs are pinned by revision and SHA-256 in `prepare_qa.py`.

- MuSiQue uses the labeled first-hop answer as the clue and the annotated two-step decomposition as the guide. The sample comes from 1,220 eligible examples. Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot and Ashish Sabharwal, 2022. [MuSiQue and CC BY 4.0 data terms](https://github.com/StonyBrookNLP/musique)
- HotpotQA supplies supporting sentences but no labeled intermediate answer. The sampler keeps bridge questions in which the first supporting passage explicitly mentions the second title in a labeled sentence and the second title or supporting sentences contain the answer. It requires an unambiguous direction, strips a final parenthetical title qualifier and uses the resulting title as the clue. The sample comes from 2,709 eligible examples. This favors explicit links. Zhilin Yang et al., 2018. The adapted HotpotQA records retain CC BY-SA 4.0. [HotpotQA and data terms](https://hotpotqa.github.io/)

## Comparisons

| Condition | Information flow |
| --- | --- |
| Single | One agent sees every passage. |
| Planned team | A leader sees the question and writes instructions for two parallel readers. The final agent sees the question and their reports. |
| Guided team | Both readers get the two supporting passage IDs and hints about what to extract. The guide supplies neither the intermediate clue nor the final answer in this cohort. Reader and final-agent budgets match the planned team. |
| Shortcut controls | One agent gets the question alone, the first supporting passage alone, or the second alone. |

Each team runs twice per question. In one layout, a reader has both clues. In the other, the second clue swaps places with a similar-length distractor in the other reader's set. The first clue stays put, the complete set of passages stays fixed, and both readers keep the same passage counts. A swap also changes within-reader order and distractor composition. The guided comparison measures the combined benefit of supplied routing and task hints.

The full design has 480 evaluations and 1,080 model calls. Each evaluation has a 32,000-token ceiling including prompts and completions. The ledger's Gemma 3 12B model, DeepInfra BF16 endpoint and sampling settings are reused. Generated responses determine actual spending. The guided team leaves its planner allowance unused.

## Running from the repository root

The prepared questions are ready for use. Python 3.9+ and the `tokenizers` package are required. The runner reads `OPENROUTER_API_KEY` from the process environment. It checkpoints after each condition.

```sh
python -m pip install tokenizers
python -m unittest test_qa
python scripts/run_qa.py results/qa_pilot/cases.jsonl --output results/qa_pilot/gemma12b.jsonl --resume
```

Use `--dataset musique --limit 1` for one question. Removing these options and using the same output with `--resume` fills in the rest. Use `--summary` to read existing logs without sending requests. To reconstruct the pilot file, install `pyarrow` and choose a fresh output path.

```sh
python scripts/prepare_qa.py --cache /tmp/qa-source --output /tmp/qa-pilot-cases.jsonl
```

## Reading the results

Answer exact match and token F1 use normalized text and accept supplied answer aliases. The evidence score compares cited passage IDs with the two supporting IDs. It operates at paragraph level on both datasets. The clue measure checks for the intermediate name in the first-hop reader's report as a case-insensitive whole phrase. It can miss paraphrases or alternate names and can count a mention used incorrectly. The log keeps the reports, whether the source passage was cited, and whether the leader had already named the clue, so individual decisions can be checked.

Compare planned and guided teams on matched question IDs. Inspect whether a missing clue predicts a wrong final answer and how often the correct clue was passed but the final answer was wrong. Report the full sample first, then the subset on which all three shortcut controls missed the answer. Each summary includes the number of paired questions, actual tokens, and output tokens generated in sequence. One question contributes to multiple conditions, so the 480 evaluations are 60 distinct questions.
