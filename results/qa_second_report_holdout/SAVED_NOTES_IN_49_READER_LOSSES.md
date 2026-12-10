# Where the single agent got the answer in the 49 second-reader losses

In 42 of these 49 matched runs, the accepted answer first appeared in the single agent’s final response. The second batch contained the relevant benchmark fact in 34. In the other eight, it contained the accepted name or county while leaving a relationship unsupported or describing a different place. Six further notes already contained the answer wording with a different or unresolved subject. One contained a clear, correctly linked answer that the reader dropped. These 49 runs span 19 of the 60 fresh questions. [Parent audit](SINGLE_CORRECT_TEAM_WRONG.md)

| What the records show | Gemma 3 12B | Qwen3-14B | Runs |
|---|---:|---:|---:|
| Absent from notes, second half supplies the requested fact about the benchmark subject | 14 | 20 | 34 |
| Absent from notes, second half supplies the name or county with an unsupported link | 5 | 3 | 8 |
| Accepted wording in notes with a different or unresolved subject | 3 | 3 | 6 |
| Complete answer already in notes | 0 | 1 | 1 |

The 49 runs are the 42 absent or wrong reports plus the seven partial or misassigned reports in the parent audit. All had a completed final call. I matched question, model, seed and reader ceiling, checked the saved baseline and upstream file hashes, and verified that the second reader received the exact notes used by the single agent. Both had the same second batch of ten passages. I compared the full notes, the single agent’s full answer and citations, the second report, and the frozen passage text. Labels use the original grades. A citation shows which passage the model named, and cannot establish what caused a particular answer. [Frozen passages](../qa_handoff_holdout/baseline/cases.jsonl.gz) · [Saved-notes experiment](../../scripts/run_qa_saved_notes.py)

Of the 34 runs with a second-half passage supporting the requested fact about the benchmark subject, 33 single-agent replies cited that passage. The exception was John Knox’s death year. In three Mido runs both methods found the name, and the single agent earned credit for selecting him without establishing the third-club link. In three of the five Aeson runs the notes missed Jason and the final gave the right father’s name without explaining the first hop.

The eight weakly supported answers come from two questions. In six, the cited cast list names Jennifer Connelly and Paul Bettany together and says nothing about their marriage. In two, the station is licensed in Montana and the cited county belongs to the Michigan namesake. These are benchmark wins with limited evidence for the requested connection.

## Paired runs

Each row links to the saved note and single-agent answer, then the second-reader report. Select the indicated ceiling. The evidence IDs shown come from the single agent’s final response.

### Slonim’s father

The notes identify Dovber Schneuri as second Rebbe and leave his successor open. D17 identifies Menachem Mendel Schneersohn as the third Rebbe. All three single-agent replies cite D17. One also calls him Dovber’s son, which D17 does not establish.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 42 | 768 | Answer available in second batch | D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--42--2hop__125412_544665.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__125412_544665.json) |
| Qwen | 42 | 384 | Answer available in second batch | D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__125412_544665.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__125412_544665.json) |
| Qwen | 242 | 768 | Answer available in second batch | D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__125412_544665.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__125412_544665.json) |

### Richard’s departure

The notes identify Richard as Henry’s opponent and omit the departure month. D09 dates his departure from the Holy Land to October 1192. The reports offer September or leave the month open.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 142 | 384 | Answer available in second batch | D18, D09 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__13986_161674.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__13986_161674.json) |
| Qwen | 242 | 384 | Answer available in second batch | D09 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__13986_161674.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__13986_161674.json) |
| Qwen | 242 | 768 | Answer available in second batch | D09 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__13986_161674.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__13986_161674.json) |

### Mido’s clubs

The notes focus on Maghull and omit Mido. D12 links Mido to Ajax, West Ham and Barnsley, the benchmark club. Both outputs mention Mido. The single agent selects him without establishing the Barnsley link. The team also selects other players.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Answer available in second batch | D12, D18 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--42--2hop__198459_61845.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__198459_61845.json) |
| Gemma | 142 | 384 | Answer available in second batch | D12, D18 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__198459_61845.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__198459_61845.json) |
| Gemma | 242 | 384 | Answer available in second batch | D12, D18 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__198459_61845.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__198459_61845.json) |

### Adam Smith Prize

The notes identify Adam Smith and leave the issuer open. D06 places the prize at the University of Cambridge. The single agent answers Cambridge and the report supplies no institution.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 142 | 768 | Answer available in second batch | D06 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__20536_96912.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__20536_96912.json) |

### Dutch Republic population

The notes give the number of Huguenot arrivals and mistakenly equate it with the country’s population. D07 separately puts the Dutch population at about two million. The single agent distinguishes the figures and the report omits two million.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 242 | 384 | Answer available in second batch | D11, D03, D07 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__40485_40502.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__40485_40502.json) |

### Thomas Nabbes’s education

The notes name the playwright and leave his education open. D13 says he was educated at Exeter College, Oxford. Both single-agent replies and both reports cite D13. Only the single agent gives the college.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Answer available in second batch | D13 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__505860_650613.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__505860_650613.json) |
| Qwen | 142 | 768 | Answer available in second batch | D13 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__505860_650613.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__505860_650613.json) |

### Jason’s father

The notes favor Josh or leave the winner unresolved. D14 identifies Aeson as the father of the mythological Jason. The single agent gives Aeson and cites D14 without demonstrating the connection to the challenge winner.

The notes identify Jason as the challenge winner and leave the father unnamed. D14 identifies Aeson as the father of the mythological Jason. The report retains Jason and still gives no father.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 42 | 384 | Answer available in second batch | D14 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__64537_482364.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__64537_482364.json) |
| Qwen | 142 | 384 | Answer available in second batch | D14 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__64537_482364.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__64537_482364.json) |
| Qwen | 142 | 768 | Answer available in second batch | D14 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__64537_482364.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__64537_482364.json) |
| Qwen | 242 | 384 | Answer available in second batch | D14 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__64537_482364.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__64537_482364.json) |
| Qwen | 242 | 768 | Answer available in second batch | D14 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__64537_482364.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__64537_482364.json) |

### University of Oklahoma workforce

The notes name the University of Oklahoma and ask for its staff count. D01 lists 11,900 in a list of employers. Both single-agent replies give that number, although one calls it a faculty count. The report omits the figure.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Answer available in second batch | D01 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__658472_5385.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__658472_5385.json) |
| Gemma | 242 | 768 | Answer available in second batch | D01 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__658472_5385.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__658472_5385.json) |

### Bank of America CEO

The notes name Bank of America and suggest Ken Lewis for the acquisition year. D10 names Brian Moynihan as CEO and dates his promotion to 2010. The single agent chooses the benchmark CEO and the report sticks with the acquisition-year interpretation.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 42 | 768 | Answer available in second batch | D10 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__6827_86319.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__6827_86319.json) |

### Stevensville’s county

The notes place the radio station in Stevensville, Montana. D16 gives Berrien County for Stevensville, Michigan. The single agent gives the benchmark county and cites D16, crossing state lines. The report offers Flathead County for the Montana location.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Second batch supplies a name or county | D16 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__731584_700117.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__731584_700117.json) |
| Qwen | 142 | 768 | Second batch supplies a name or county | D16 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__731584_700117.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__731584_700117.json) |

### Paul Bettany’s spouse

The notes identify Paul Bettany and omit Jennifer Connelly. D20 lists Connelly and Bettany in the cast of A Beautiful Mind. It gives no marital relationship. Each single-agent answer names Connelly and cites D20. The report omits her.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Second batch supplies a name or county | D08, D20 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--42--2hop__73719_510545.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__73719_510545.json) |
| Gemma | 42 | 768 | Second batch supplies a name or county | D20 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--42--2hop__73719_510545.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__73719_510545.json) |
| Gemma | 142 | 768 | Second batch supplies a name or county | D20 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__73719_510545.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__73719_510545.json) |
| Gemma | 242 | 384 | Second batch supplies a name or county | D20 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__73719_510545.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__73719_510545.json) |
| Gemma | 242 | 768 | Second batch supplies a name or county | D20 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__73719_510545.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__73719_510545.json) |
| Qwen | 42 | 768 | Second batch supplies a name or county | D20 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__73719_510545.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__73719_510545.json) |

### Valerie Hobson’s spouse

The notes identify Valerie Hobson and leave her real-life spouse open. D03 names her as John Profumo’s wife. Both single-agent answers cite D03 and both reports omit him.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 42 | 384 | Answer available in second batch | D09, D03 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__765678_310556.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__765678_310556.json) |
| Qwen | 242 | 384 | Answer available in second batch | D03 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__765678_310556.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__765678_310556.json) |

### John Knox’s death year

The notes identify John Knox and assign him a contradictory 1918 death chronology. D11 gives his lifespan ending in 1572. The single agent supplies 1572 and cites D06, which does not contain the year. The source of the correction cannot be established from the citation.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 242 | 768 | Answer available in second batch | D06 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__799936_20273.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__799936_20273.json) |

### Nigel Noble’s Oscar

The notes describe a feature-documentary nomination. D11 describes Noble’s win for the documentary short Close Harmony at the 54th Academy Awards. The single agent gives that award and the reports stay with the nomination.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 142 | 384 | Answer available in second batch | D11 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__805610_392181.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__805610_392181.json) |
| Gemma | 242 | 384 | Answer available in second batch | D11 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__805610_392181.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__805610_392181.json) |
| Gemma | 242 | 768 | Answer available in second batch | D11 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__805610_392181.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__805610_392181.json) |

### Governor-General title

The notes contain the accepted office title and associate it with Bentinck. The single agent retains Bentinck and earns credit for the title. The report also contains the title, and the team answers with a person. D19 identifies the benchmark subject, Warren Hastings.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 42 | 384 | Answer wording in notes | D13, D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--42--2hop__80834_148696.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--42--2hop__80834_148696.json) |
| Gemma | 142 | 384 | Answer wording in notes | D13, D17, D19 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__80834_148696.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__80834_148696.json) |
| Gemma | 242 | 384 | Answer wording in notes | D13, D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__80834_148696.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__80834_148696.json) |

### Audrey Hepburn’s Tony

The notes identify Hepburn and omit her role in Ondine. D13 expressly names the play and award. Both single-agent replies cite it and both reports omit the winning role.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 42 | 384 | Answer available in second batch | D13 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__81379_84616.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__81379_84616.json) |
| Qwen | 142 | 384 | Answer available in second batch | D13 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__81379_84616.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__81379_84616.json) |

### Mauro Scocco’s birth date

The notes identify Scocco as the performer and leave his birth date open. D04 gives 11 September 1962. Each single-agent answer cites D04 and each report says the date is unavailable.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Answer available in second batch | D04 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__861047_110949.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__861047_110949.json) |
| Qwen | 242 | 384 | Answer available in second batch | D04 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__861047_110949.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__861047_110949.json) |
| Qwen | 242 | 768 | Answer available in second batch | D04 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__861047_110949.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__861047_110949.json) |

### Alexander’s death year

The notes identify Alexander as the winner and ask for the year of his death. D17 gives 323 BC. Both single-agent replies cite D17 and both reports omit the year.

The notes explicitly give Alexander’s death as 323 BC and describe it as prior knowledge. D17 independently gives the same date. The report says the date is missing. The single agent answers 323 BC and cites D10, which identifies the battle winner.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Gemma | 142 | 768 | Answer available in second batch | D10, D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--142--2hop__87953_17335.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--142--2hop__87953_17335.json) |
| Gemma | 242 | 768 | Answer available in second batch | D17 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/gemma-3-12b-it--242--2hop__87953_17335.json) · [Second report](../qa_saved_notes_holdout/runs/gemma-3-12b-it--242--2hop__87953_17335.json) |
| Qwen | 42 | 768 | Clear answer in notes | D10 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--42--2hop__87953_17335.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--42--2hop__87953_17335.json) |

### Robert Serber’s project

The notes name the Manhattan Project in connection with other people or projects. D16 links it to Serber. The single agent gives the project without naming Serber or citing D16. The report selects the Dayton Project. In one run it also names the Manhattan Project as its parent.

| Model | Seed | Ceiling | Finding | Final citations | Records |
|---|---:|---:|---|---|---|
| Qwen | 142 | 384 | Answer wording in notes | D15 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__90773_715759.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__90773_715759.json) |
| Qwen | 142 | 768 | Answer wording in notes | D04, D15 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--142--2hop__90773_715759.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--142--2hop__90773_715759.json) |
| Qwen | 242 | 768 | Answer wording in notes | D14, D17, D13, D15, D12 | [Notes and single answer](../qa_handoff_holdout/baseline/runs/qwen3-14b--242--2hop__90773_715759.json) · [Second report](../qa_saved_notes_holdout/runs/qwen3-14b--242--2hop__90773_715759.json) |
