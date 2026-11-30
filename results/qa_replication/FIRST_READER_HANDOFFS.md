# What the first reader passes forward

The second reader receives the first reader’s entire generated report, verbatim. Its prompt contains the original question, the planner’s complete instruction, the report, and then its own ten passages. For evidence from the first batch, the second reader relies on whatever the report quotes or summarizes. I reconstructed both reader requests in all 720 split evaluations and matched the stored request hashes using the recorded seeds and output allowances. [Prompt construction](../../run_qa_handoff.py#L83-L93) · [Reader instructions](../../run_qa.py#L19-L26)

Both readers get the same system instruction to send a factual report to the final answerer. The planner is told the readers work in parallel. A plan can name separate tasks for “Reader 1” and “Reader 2,” but each worker sees the whole plan and its prompt gives it no explicit role number. The harness actually calls them sequentially. The first sometimes writes both sides of the exchange before the second has read anything. [Planner and worker prompts](../../run_qa.py#L86-L102) · [Sequential execution](../../run_qa_budget.py#L120-L132)

## Contents in the 153 single-correct, team-wrong pairs

| What the first report said about the final fact | Gemma 3 12B | Qwen3-14B | Total |
|---|---:|---:|---:|
| Said the answer or supporting evidence was missing, without supplying a candidate for it | 19 | 65 | 84 |
| Offered a different or partial answer, or answered a related question | 39 | 23 | 62 |
| Included the benchmark answer, sometimes alongside qualifications or alternatives | 2 | 5 | 7 |

The first report clearly identified the intermediate clue in 118 of the 153. Of those 118, it also declared the final fact missing in 66, offered a different or partial answer in 47, and included the expected answer in five. In 78 of the 84 pairs that started with a missing-answer report, the second report also omitted the expected answer. In the other six it supplied the answer, which the final call failed to select.

These counts describe the selected losses on 37 questions. The 153 handoffs contain 106 distinct first-report texts when deduplicated within question. Those 106 break down as 54 missing-answer reports, 47 different or partial answers, and five that include the reference. I classified the text manually. If an answer was present alongside a disclaimer, I counted the answer it supplied. Mere mentions attached to an unrelated person or event did not count as providing the benchmark answer. Alternate answers can be supported by a passage even when the benchmark expects something different. [All 153 plans, verbatim handoffs, second reports, and labels](first_reader_handoffs.jsonl) · [Outcome selection and grading](README.md)

## Two comparisons across seeds

**Tanzania, Qwen, seed 42.** The planner told the first reader to send the name of the country. The first reader sent both of these paragraphs:

> Reader 1: The country where it is estimated that a hunter spends fifty to one hundred times that of the average ecotourist is Tanzania. (D14)
>
> Reader 2: The permanent representative to the United Nations of Tanzania is not provided in the given passages.

The actual second reader had D07, which named Modest Jonathan Mero, but repeated the absence claim. Seed 242 produced the identical first report and also missed. At seed 142 the first report again said the name was unavailable, this time without speaking for “Reader 2.” The second reader retrieved Mero from D07 and the team answered correctly. Both note limits showed the same pattern. The seed and plan varied together, so these runs cannot isolate the effect of the role label. [Seed 42](runs/qwen3-14b--42--2hop__39954_65371.json) · [Seed 142](runs/qwen3-14b--142--2hop__39954_65371.json) · [Seed 242](runs/qwen3-14b--242--2hop__39954_65371.json)

**Saul’s spouse, Qwen.** The question, documents, and plan were identical at all three seeds. At seed 142, the first reader named Saul and wrote “The name of Saul's spouse is not explicitly mentioned in the provided passage (D10).” D10 actually says “Saul married Ahinoam, daughter of Ahimaaz.” The second reader had D09, which also identifies her, and repeated the first report verbatim. At seed 42, the first reader supplied Ahinoam with a citation to D10. The second reader repeated that report verbatim and the team was correct. The single agent answered Ahinoam at all three seeds and both limits. A handoff rule that always suppresses final-answer candidates would discard evidence in the successful run. [Seed 142](runs/qwen3-14b--142--2hop__49887_573255.json) · [Seed 42](runs/qwen3-14b--42--2hop__49887_573255.json) · [Frozen source passages](cases.jsonl.gz)
