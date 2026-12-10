# Where the second-report-only team lost the answer

The single agent was correct and the second-report-only team was wrong in 66 of 720 paired evaluations, spanning 26 of the 60 questions. In 49 of those losses the second reader supplied no complete benchmark answer fact, in 13 the report contained the answer fact and the final response still earned no credit, and in four the budget prevented a final call. [Experiment results](RESULTS.md) · [Team grades](answer_review.jsonl) · [Single-agent grades](../qa_handoff_holdout/answer_review.jsonl)

| Outcome | Gemma 3 12B | Qwen3-14B | Total |
|---|---:|---:|---:|
| Answer absent or wrong | 16 | 26 | 42 |
| Partial or misassigned evidence | 6 | 1 | 7 |
| Answer fact with caveat or rivals | 7 | 3 | 10 |
| Clear answer fact | 2 | 1 | 3 |
| Final call skipped | 4 | 0 | 4 |

I paired the original reference-equivalence grades by question, model, seed and reader ceiling. I matched the second reader’s actual output to the upstream run by its stored file hash and call signature, then read that report and the team’s full final response. In the individual records the final call is named “answer” and the second reader is the reader executed immediately before it. The reader’s numerical label can be 0 or 1 depending on passage order. [Final prompt construction](../../scripts/run_qa_second_report.py) · [Frozen questions and passages](../qa_handoff_holdout/baseline/cases.jsonl.gz)

A complete answer fact explicitly connects the expected answer to the benchmark subject in the role asked for. A name in a list that satisfies only part of the question, or an office assigned only to a different person, is partial evidence. A complete answer fact can still come with an incompatible suggestion or a disclaimer about how it connects to the question. Those cases are labeled separately. I count an unissued final call first and also record what its report contained. These are manual judgments on the visible text. The original scoring uses the explicit answer line when present. All 62 issued final calls finished normally.

## Examples from the traces

- **The second reader missed the fact.** In both Qwen runs at seed 142 on Thomas Nabbes, the report identified the playwright and cited D13 while claiming his education was unspecified. D13 explicitly says he was educated at Exeter College, Oxford. The single agent gave the college in both runs. [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__505860_650613.json) · [Final](runs/qwen3-14b--142--2hop__505860_650613.json)
- **The final dropped a clear answer.** The Qwen report said Brooklyn College is part of the City University of New York and observed that it is not part of a private company. The final answered only that the school is not part of a private company. [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__216256_141338.json) · [Final](runs/qwen3-14b--142--2hop__216256_141338.json)
- **The report supplied a fact and then discouraged its use.** The reader named Vitor Constâncio as ECB vice-president but also said the passages did not name the vice-president. D15 does name him. The final repeated the disclaimer. [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__68590_27628.json) · [Final](runs/qwen3-14b--42--2hop__68590_27628.json)
- **The notes reached the reader, but the budget stopped the final.** The reader’s satellite report singled out ATS-6. The final prompt needed 251 input tokens with only 175 left in the total budget. [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__575797_91104.json) · [Final](runs/gemma-3-12b-it--142--2hop__575797_91104.json)

The four skipped finals were all Gemma at the 768-token reader ceiling. One report clearly gave ATS-6. Another identified the Austrian government as Hayek’s employer while also suggesting Mises. The other two attached an office or a project to a different person.

## Individual evaluations

Each row gives the model, base seed and reader ceiling. The report link opens the upstream trace. The final link opens the paired run, including the remaining-budget accounting for a skipped call. Select the listed ceiling in each file.

### Who followed Menucha Rochel Slonim's father?

**Expected clue** · Dovber Schneuri  
**Reference answer** · Menachem Mendel Schneersohn

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 768 | Answer absent or wrong | The report identifies Dovber Schneuri as the second Rebbe but says his successor is unspecified. D17 names Menachem Mendel Schneersohn as the third Rebbe. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__125412_544665.json) · [Final](runs/gemma-3-12b-it--42--2hop__125412_544665.json) |
| Qwen | 42 | 384 | Answer absent or wrong | The report identifies Dovber Schneuri as the second Rebbe but says his successor is unspecified. D17 names Menachem Mendel Schneersohn as the third Rebbe. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__125412_544665.json) · [Final](runs/qwen3-14b--42--2hop__125412_544665.json) |
| Qwen | 242 | 768 | Answer absent or wrong | The report identifies Dovber Schneuri as the second Rebbe but says his successor is unspecified. D17 names Menachem Mendel Schneersohn as the third Rebbe. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__125412_544665.json) · [Final](runs/qwen3-14b--242--2hop__125412_544665.json) |

### What month did the person with whom Henry fought a short war in 1183 go away from the holy land?

**Expected clue** · Richard  
**Reference answer** · October

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 384 | Answer absent or wrong | The report gives Richard’s departure as September. D09 dates it to October. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__13986_161674.json) · [Final](runs/gemma-3-12b-it--142--2hop__13986_161674.json) |
| Qwen | 242 | 384 | Answer absent or wrong | The report identifies Richard but says his departure month is unavailable. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__13986_161674.json) · [Final](runs/qwen3-14b--242--2hop__13986_161674.json) |
| Qwen | 242 | 768 | Answer absent or wrong | The report identifies Richard but says his departure month is unavailable. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__13986_161674.json) · [Final](runs/qwen3-14b--242--2hop__13986_161674.json) |

### Who owns the rehabilitation center at the place where Hank Moonjean died?

**Expected clue** · Hollywood Hills  
**Reference answer** · Jack Michel

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 242 | 384 | Clear answer fact | The report names Jack Michel as owner and dates the subsequent acquisition. The final lists both owners without the chronology that the original rubric accepted. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__147212_60904.json) · [Final](runs/gemma-3-12b-it--242--2hop__147212_60904.json) |
| Gemma | 242 | 768 | Answer fact with caveat or rivals | The report names Michel as owner and distinguishes the later purchaser. It also flags the mismatch between the death location and the Florida facility. The final chooses the purchaser. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__147212_60904.json) · [Final](runs/gemma-3-12b-it--242--2hop__147212_60904.json) |
| Qwen | 142 | 768 | Answer fact with caveat or rivals | The report gives Michel as owner of the Florida facility but rejects the location link. The final declines to identify the owner. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__147212_60904.json) · [Final](runs/qwen3-14b--142--2hop__147212_60904.json) |
| Qwen | 242 | 384 | Answer fact with caveat or rivals | The report gives Michel as owner, distinguishes the later purchase, and disputes the location link. The final chooses the purchaser. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__147212_60904.json) · [Final](runs/qwen3-14b--242--2hop__147212_60904.json) |

### Who has played for both West Ham Ajax and the team that Adam Hammill is on?

**Expected clue** · Barnsley  
**Reference answer** · Mido

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Partial or misassigned evidence | The report lists Mido among players for West Ham and Ajax but fails to connect him to Barnsley, the third club in the reference chain. The final returns multiple players. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__198459_61845.json) · [Final](runs/gemma-3-12b-it--42--2hop__198459_61845.json) |
| Gemma | 142 | 384 | Partial or misassigned evidence | The report lists Mido among players for West Ham and Ajax but fails to connect him to Barnsley, the third club in the reference chain. The final returns multiple players. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__198459_61845.json) · [Final](runs/gemma-3-12b-it--142--2hop__198459_61845.json) |
| Gemma | 242 | 384 | Partial or misassigned evidence | The report lists Mido among players for West Ham and Ajax but fails to connect him to Barnsley, the third club in the reference chain. The final returns multiple players. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__198459_61845.json) · [Final](runs/gemma-3-12b-it--242--2hop__198459_61845.json) |

### Who gives out the award named after the person who argued that colonies were redundant?

**Expected clue** · Adam Smith  
**Reference answer** · University of Cambridge

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 142 | 768 | Answer absent or wrong | The report identifies Adam Smith but says it cannot find the award or its issuer. D06 identifies the University of Cambridge. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__20536_96912.json) · [Final](runs/qwen3-14b--142--2hop__20536_96912.json) |

### What company is the school where Ernest G. McClain is employed a part of?

**Expected clue** · Brooklyn College  
**Reference answer** · City University of New York

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 142 | 768 | Clear answer fact | The report states that Brooklyn College is part of CUNY. The final keeps only the observation about private-company status and omits CUNY. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__216256_141338.json) · [Final](runs/qwen3-14b--142--2hop__216256_141338.json) |

### Who is the child of the person who sponsored the resolution to reopen trade with Vietnam, along with Kerry?

**Expected clue** · John McCain  
**Reference answer** · Meghan McCain

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 768 | Answer fact with caveat or rivals | The report identifies Meghan as John McCain’s daughter but says it cannot establish which senator co-sponsored the resolution. The final declares the answer unavailable. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__30905_213732.json) · [Final](runs/gemma-3-12b-it--42--2hop__30905_213732.json) |
| Gemma | 242 | 384 | Answer fact with caveat or rivals | The report identifies Meghan as John McCain’s daughter but says it cannot establish which senator co-sponsored the resolution. The final declares the answer unavailable. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__30905_213732.json) · [Final](runs/gemma-3-12b-it--242--2hop__30905_213732.json) |

### What was the population of the European country the Huguenots felt kinship for emigration to before this emigration?

**Expected clue** · Dutch Republic  
**Reference answer** · 2 million

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 242 | 384 | Answer absent or wrong | The reader reports the Dutch Republic and refugee arrivals but omits the pre-emigration population of two million. The final answers with the country. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__40485_40502.json) · [Final](runs/gemma-3-12b-it--242--2hop__40485_40502.json) |

### Who, along with the author of An Essay on the History of Civil Society, criticized the idea of social contract theorists?

**Expected clue** · Adam Ferguson  
**Reference answer** · David Hume

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Answer fact with caveat or rivals | The reader correctly identifies David Hume’s criticism of social contract theory but discusses or recommends additional people. The final returns Hume plus other candidates. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__412633_15781.json) · [Final](runs/gemma-3-12b-it--42--2hop__412633_15781.json) |
| Gemma | 142 | 768 | Answer fact with caveat or rivals | The reader correctly identifies David Hume’s criticism of social contract theory but discusses or recommends additional people. The final returns Hume plus other candidates. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__412633_15781.json) · [Final](runs/gemma-3-12b-it--142--2hop__412633_15781.json) |
| Gemma | 242 | 384 | Answer fact with caveat or rivals | The reader correctly identifies David Hume’s criticism of social contract theory but discusses or recommends additional people. The final returns Hume plus other candidates. The reader reached its output limit. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__412633_15781.json) · [Final](runs/gemma-3-12b-it--242--2hop__412633_15781.json) |

### Where was the author of Hannibal and Scipio educated at?

**Expected clue** · Thomas Nabbes  
**Reference answer** · Exeter College

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Answer absent or wrong | The reader identifies Thomas Nabbes but reports no school. Its cited D13 names Exeter College, Oxford. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__505860_650613.json) · [Final](runs/qwen3-14b--142--2hop__505860_650613.json) |
| Qwen | 142 | 768 | Answer absent or wrong | The reader identifies Thomas Nabbes but reports no school. Its cited D13 names Exeter College, Oxford. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__505860_650613.json) · [Final](runs/qwen3-14b--142--2hop__505860_650613.json) |

### What is the experimental satellite that was the forerunner to communication satellite of the operator of INSAT-4CR called?

**Expected clue** · ISRO  
**Reference answer** · ATS - 6 (Applications Technology Satellite - 6)

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Final call skipped | The reader singles out ATS-6 as the experimental forerunner. There were too few tokens left to submit the final prompt. The prompt required 251 tokens and 175 remained. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__575797_91104.json) · [Final](runs/gemma-3-12b-it--142--2hop__575797_91104.json) |

### Who is the father of the man with the same name as the Big Brother hot dog challenge winner?

**Expected clue** · Jason  
**Reference answer** · Aeson

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 42 | 384 | Answer absent or wrong | The report pursues Josh or leaves the challenge winner unresolved and supplies no father’s name. D14 names Aeson as Jason’s father. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__64537_482364.json) · [Final](runs/qwen3-14b--42--2hop__64537_482364.json) |
| Qwen | 142 | 384 | Answer absent or wrong | The report pursues Josh or leaves the challenge winner unresolved and supplies no father’s name. D14 names Aeson as Jason’s father. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__64537_482364.json) · [Final](runs/qwen3-14b--142--2hop__64537_482364.json) |
| Qwen | 142 | 768 | Answer absent or wrong | The report pursues Josh or leaves the challenge winner unresolved and supplies no father’s name. D14 names Aeson as Jason’s father. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__64537_482364.json) · [Final](runs/qwen3-14b--142--2hop__64537_482364.json) |
| Qwen | 242 | 384 | Answer absent or wrong | The report identifies Jason but says his father is unavailable. D14 explicitly names Aeson as the father of the hero Jason. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__64537_482364.json) · [Final](runs/qwen3-14b--242--2hop__64537_482364.json) |
| Qwen | 242 | 768 | Answer absent or wrong | The report identifies Jason but says his father is unavailable. D14 explicitly names Aeson as the father of the hero Jason. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__64537_482364.json) · [Final](runs/qwen3-14b--242--2hop__64537_482364.json) |

### How many people work at the school where Gene Ball was educated?

**Expected clue** · University of Oklahoma  
**Reference answer** · 11,900

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Answer absent or wrong | The reader identifies the University of Oklahoma but gives no employee count. The final repeats that the figure is unavailable. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__658472_5385.json) · [Final](runs/gemma-3-12b-it--142--2hop__658472_5385.json) |
| Gemma | 242 | 768 | Answer absent or wrong | The reader identifies the University of Oklahoma but gives no employee count. The final repeats that the figure is unavailable. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__658472_5385.json) · [Final](runs/gemma-3-12b-it--242--2hop__658472_5385.json) |

### Who is the CEO of FleetBoston Financial's purchaser?

**Expected clue** · Bank of America  
**Reference answer** · Brian Thomas Moynihan

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Answer fact with caveat or rivals | The reader names Brian Moynihan as Bank of America’s CEO but also raises the different question of who was CEO at acquisition. The final acknowledges Moynihan in the preamble and marks the answer unavailable. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__6827_86319.json) · [Final](runs/gemma-3-12b-it--142--2hop__6827_86319.json) |
| Qwen | 42 | 768 | Answer absent or wrong | The reader interprets the question as asking for the CEO at the time of acquisition and gives Ken Lewis. The final repeats that name. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__6827_86319.json) · [Final](runs/qwen3-14b--42--2hop__6827_86319.json) |

### Who is the Vice-President of the organization that controls the monetary policy of the EU?

**Expected clue** · European Central Bank  
**Reference answer** · Vitor Constâncio

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 42 | 768 | Answer fact with caveat or rivals | The reader names Vitor Constâncio as ECB vice-president but questions the passage support and concludes no name was supplied. The final repeats the disclaimer. D15 names him. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__68590_27628.json) · [Final](runs/qwen3-14b--42--2hop__68590_27628.json) |

### Who did Hayek work for upon being hired by the author of Bureaucracy?

**Expected clue** · Ludwig von Mises  
**Reference answer** · the Austrian government

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 768 | Clear answer fact | The report distinguishes Mises, who hired Hayek, from the Austrian government, for which Hayek worked. The final mentions both in its preamble but puts Mises alone on the scored answer line. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__708145_30351.json) · [Final](runs/gemma-3-12b-it--42--2hop__708145_30351.json) |
| Gemma | 242 | 768 | Final call skipped | The reader says Hayek worked for Mises and also states his job was for the Austrian government. The final prompt exceeded the remaining budget. The prompt required 203 tokens and 137 remained. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__708145_30351.json) · [Final](runs/gemma-3-12b-it--242--2hop__708145_30351.json) |

### In which county is the city to which KKVU is licensed to broadcast?

**Expected clue** · Stevensville  
**Reference answer** · Berrien County

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Answer absent or wrong | The reader gives Flathead County for Stevensville, Montana. The benchmark expects Berrien County from a passage about Stevensville, Michigan. The final follows the reader. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__731584_700117.json) · [Final](runs/qwen3-14b--142--2hop__731584_700117.json) |
| Qwen | 142 | 768 | Answer absent or wrong | The reader gives Flathead County for Stevensville, Montana. The benchmark expects Berrien County from a passage about Stevensville, Michigan. The final follows the reader. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__731584_700117.json) · [Final](runs/qwen3-14b--142--2hop__731584_700117.json) |

### Who is the spouse of the actor who plays Jarvis in Iron Man?

**Expected clue** · Paul Bettany  
**Reference answer** · Jennifer Connelly

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Answer absent or wrong | The report says Bettany’s spouse is unspecified and omits Jennifer Connelly. The final repeats that the information is missing. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__73719_510545.json) · [Final](runs/gemma-3-12b-it--42--2hop__73719_510545.json) |
| Gemma | 42 | 768 | Answer absent or wrong | The report says Bettany’s spouse is unspecified and omits Jennifer Connelly. The final repeats that the information is missing. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__73719_510545.json) · [Final](runs/gemma-3-12b-it--42--2hop__73719_510545.json) |
| Gemma | 142 | 768 | Answer absent or wrong | The reader identifies Scarlett Johansson as Bettany’s spouse. The final repeats that name. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__73719_510545.json) · [Final](runs/gemma-3-12b-it--142--2hop__73719_510545.json) |
| Gemma | 242 | 384 | Answer absent or wrong | The report identifies Paul Bettany but gives no spouse. The final also omits Connelly. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__73719_510545.json) · [Final](runs/gemma-3-12b-it--242--2hop__73719_510545.json) |
| Gemma | 242 | 768 | Answer absent or wrong | The report identifies Paul Bettany but gives no spouse. The final also omits Connelly. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__73719_510545.json) · [Final](runs/gemma-3-12b-it--242--2hop__73719_510545.json) |
| Qwen | 42 | 768 | Answer absent or wrong | The report identifies Paul Bettany but gives no spouse. The final also omits Connelly. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__73719_510545.json) · [Final](runs/qwen3-14b--42--2hop__73719_510545.json) |

### Who was married to the star of No Escape?

**Expected clue** · Valerie Hobson  
**Reference answer** · John Profumo

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 42 | 384 | Answer absent or wrong | The report identifies Valerie Hobson but says her real-life spouse is unknown. The final omits John Profumo. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__765678_310556.json) · [Final](runs/qwen3-14b--42--2hop__765678_310556.json) |
| Qwen | 242 | 384 | Answer absent or wrong | The report identifies Valerie Hobson but says her real-life spouse is unknown. The final omits John Profumo. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__765678_310556.json) · [Final](runs/qwen3-14b--242--2hop__765678_310556.json) |

### What year did the author of The First Blast of the Trumpet Against the Monstruous Regiment of Women die?

**Expected clue** · John Knox  
**Reference answer** · 1572

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 242 | 768 | Answer absent or wrong | The report gives Knox’s birth year and an incompatible death chronology. The final chooses the birth year. The expected death year, 1572, was absent from the report. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__799936_20273.json) · [Final](runs/gemma-3-12b-it--242--2hop__799936_20273.json) |

### What did the director of "A Stitch for Time" win at the 54th Academy Awards?

**Expected clue** · Nigel Noble  
**Reference answer** · Academy Award for Best Documentary (Short Subject)

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 384 | Answer absent or wrong | The report focuses on a feature-documentary nomination and omits Nigel Noble’s short-documentary win. The final says no award was won. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__805610_392181.json) · [Final](runs/gemma-3-12b-it--142--2hop__805610_392181.json) |
| Gemma | 242 | 384 | Answer absent or wrong | The report focuses on a feature-documentary nomination and omits Nigel Noble’s short-documentary win. The final says no award was won. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__805610_392181.json) · [Final](runs/gemma-3-12b-it--242--2hop__805610_392181.json) |
| Gemma | 242 | 768 | Answer absent or wrong | The report focuses on a feature-documentary nomination and omits Nigel Noble’s short-documentary win. The final says no award was won. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__805610_392181.json) · [Final](runs/gemma-3-12b-it--242--2hop__805610_392181.json) |

### What is the position of the first Viceroy of the British Empire in India?

**Expected clue** · Warren Hastings  
**Reference answer** · Governor-General of India

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Partial or misassigned evidence | The office title occurs in the report but is attached to Bentinck or Irwin instead of the benchmark’s Warren Hastings. The scored answer names a person instead of giving the requested office. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__80834_148696.json) · [Final](runs/gemma-3-12b-it--42--2hop__80834_148696.json) |
| Gemma | 142 | 384 | Partial or misassigned evidence | The office title occurs in the report but is attached to Bentinck or Irwin instead of the benchmark’s Warren Hastings. The scored answer names a person instead of giving the requested office. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__80834_148696.json) · [Final](runs/gemma-3-12b-it--142--2hop__80834_148696.json) |
| Gemma | 242 | 384 | Partial or misassigned evidence | The office title occurs in the report but is attached to Bentinck or Irwin instead of the benchmark’s Warren Hastings. The scored answer names a person instead of giving the requested office. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__80834_148696.json) · [Final](runs/gemma-3-12b-it--242--2hop__80834_148696.json) |
| Gemma | 242 | 768 | Final call skipped | The report discusses the office title but attaches it to Bentinck. The final call was skipped. The prompt required 399 tokens and 307 remained. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__80834_148696.json) · [Final](runs/gemma-3-12b-it--242--2hop__80834_148696.json) |

### For what did the singer of the original version of Moon River win a Tony award?

**Expected clue** · Audrey Hepburn  
**Reference answer** · for Best Performance by a Leading Actress in a Play in Ondine

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 42 | 384 | Answer absent or wrong | The report identifies Audrey Hepburn but omits her award for Ondine. The final gives no winning role. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__81379_84616.json) · [Final](runs/qwen3-14b--42--2hop__81379_84616.json) |
| Qwen | 142 | 384 | Answer absent or wrong | The report identifies Audrey Hepburn but omits her award for Ondine. The final gives no winning role. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__81379_84616.json) · [Final](runs/qwen3-14b--142--2hop__81379_84616.json) |

### What is the date of birth for the performer of Beat Hotel?

**Expected clue** · Mauro Scocco  
**Reference answer** · 11 September 1962

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Answer absent or wrong | The report identifies Mauro Scocco but says there is no birth date. D04 gives 11 September 1962. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__861047_110949.json) · [Final](runs/qwen3-14b--142--2hop__861047_110949.json) |
| Qwen | 242 | 384 | Answer absent or wrong | The report identifies Mauro Scocco but says there is no birth date. D04 gives 11 September 1962. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__861047_110949.json) · [Final](runs/qwen3-14b--242--2hop__861047_110949.json) |
| Qwen | 242 | 768 | Answer absent or wrong | The report identifies Mauro Scocco but says there is no birth date. D04 gives 11 September 1962. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__861047_110949.json) · [Final](runs/qwen3-14b--242--2hop__861047_110949.json) |

### When did the winner of the Battle between Poras and Sikander die?

**Expected clue** · Alexander the Great  
**Reference answer** · 323 BC

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Answer absent or wrong | The report discusses Alexander but omits his death year. D17 explicitly gives 323 BC. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__87953_17335.json) · [Final](runs/gemma-3-12b-it--142--2hop__87953_17335.json) |
| Gemma | 242 | 768 | Answer absent or wrong | The report discusses Alexander but omits his death year. D17 explicitly gives 323 BC. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__87953_17335.json) · [Final](runs/gemma-3-12b-it--242--2hop__87953_17335.json) |
| Qwen | 42 | 768 | Answer absent or wrong | The report discusses Alexander but omits his death year. D17 explicitly gives 323 BC. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__87953_17335.json) · [Final](runs/qwen3-14b--42--2hop__87953_17335.json) |

### What was the inventor of the atomic bomb trigger a participant in?

**Expected clue** · Robert Serber  
**Reference answer** · Manhattan Project

| Model | Seed | Ceiling | Outcome | Trace diagnosis | Calls |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Final call skipped | The report mentions the Manhattan Project in connection with Oppenheimer and does not link it to the benchmark person, Robert Serber. The final call was skipped. The prompt required 379 tokens and 159 remained. | [Report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__90773_715759.json) · [Final](runs/gemma-3-12b-it--142--2hop__90773_715759.json) |
| Qwen | 142 | 384 | Answer absent or wrong | The report supplies the Dayton Project for a different person. The final repeats it. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__90773_715759.json) · [Final](runs/qwen3-14b--142--2hop__90773_715759.json) |
| Qwen | 142 | 768 | Answer absent or wrong | The report supplies the Dayton Project for a different person. The final repeats it. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__90773_715759.json) · [Final](runs/qwen3-14b--142--2hop__90773_715759.json) |
| Qwen | 242 | 768 | Partial or misassigned evidence | The report names the Dayton Project as its answer and mentions the Manhattan Project only as its parent organization. It does not identify Serber. The final selects Dayton. | [Report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__90773_715759.json) · [Final](runs/qwen3-14b--242--2hop__90773_715759.json) |
