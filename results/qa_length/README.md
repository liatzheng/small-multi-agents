# Document length and the cost of rereading

Run the same 30 MuSiQue development questions, the same 20 article titles per question and the same ten-document reader assignments at approximately 6,000 and 12,000 total input tokens per reading. The original short condition is the previous rereading pilot. Both teams get the same expanded documents within each question and length. Score all questions at both lengths for both Gemma 3 12B and Qwen3-14B.

**Comparison.** The individual model reads all 20 documents, drafts an answer and then rereads all 20 with its draft. The team uses the original, question-only plan for that model, runs both readers afresh, gives the first-hop reader’s complete report to the second-hop reader, and combines their reports. The benchmark labels determine the direction of that handoff. Both methods have a 32,000-token total ceiling, seed 42 with the original role offsets, and the same model and sampling settings as the short experiment. The two lengths and both methods are interleaved in a fixed random order.

**Scoring.** Compare answer equivalence within each model and length using the previous pilot’s reference-based review. Score strict benchmark exact match and token F1 alongside it. Credit explicit equivalent answers, including wording and date-format differences. Reject contradictory alternatives, missing specificity, and failures to answer. Review answer texts with method, model and length masked. Reuse previously adjudicated identical answers to the same questions. Report paired wins, losses, and ties and two-sided exact paired tests with Holm adjustment across the four new model–length comparisons. A positive count difference is an observed win at that setting. The pilot has only 30 question groups. Also report actual input and output usage and any truncation.

**Documents.** Each expanded document retains the benchmark paragraph verbatim. Extra sentences come from the same titled English Wikipedia article or its redirect. The builder expands around a matching paragraph where possible and uses a deterministic anchor otherwise. It omits near-duplicate sentences, grows the two halves toward equal token targets, and reuses the medium excerpts inside the long version. Short, missing, or non-prose articles may stay unchanged. Additional article text can contain relevant facts, so this tests realistic added reading as well as length. It is not a pure distractor-padding experiment.

[Original MuSiQue data and attribution](../qa_pilot/README.md) · [Frozen inputs](cases.jsonl.gz) · [Wikipedia revisions](wiki_revisions.json)

Expanded Wikipedia prose is adapted from the contributors to the individual English Wikipedia articles and shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). For each article the manifest records the resolved title and revision ID. Open `https://en.wikipedia.org/w/index.php?oldid=REVISION_ID` for the source and its revision history. The transformations extract plain text, select excerpts and combine them with the original paragraph. The frozen input file is sufficient to reproduce inference without refreshing Wikipedia.

From the repository root, run with the same two tokenizer files used by the previous pilot. Inputs are prebuilt. The optional preparation script additionally uses `mwparserfromhell==0.7.2`. Pass an empty output directory when building new inputs. Article revisions fetched on a different date can differ.

```sh
python scripts/run_qa_length.py --gemma-tokenizer /path/to/gemma3-tokenizer.json --qwen-tokenizer /path/to/qwen14-tokenizer.json --resume
```

To regenerate the tables offline from the recorded runs, execute the following in the repository root. The scorer combines the original short-pilot reviews, exact matches, and the stored judgments of the remaining masked answers.

```sh
python scripts/score_qa_length.py
```

[Results](RESULTS.md) · [Scored answers](answer_review.jsonl) · [Review decisions](review_decisions.json)
