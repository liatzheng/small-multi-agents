# Where the new handoff lost answers on the fresh questions

Across 720 matched evaluations, the single agent with notes was correct and the new split team was wrong in 99. These losses affected 32 of the 60 fresh questions. I joined the existing reference-equivalence grades on question, model, seed, and reader limit, then manually compared the benchmark’s two-step evidence chain with the first handoff, the second report, and the final answer. [Fresh results](RESULTS.md) · [Saved grades](answer_review.jsonl) · [Frozen passages](baseline/cases.jsonl.gz)

| First handoff | Second reader omitted the answer fact | Second reader gave only partial or misassigned evidence | Second reader stated the answer fact | Runs |
|---|---:|---:|---:|---:|
| Selected the intended clue | 23 | 0 | 10 | 33 |
| Partial or conflicting clue | 12 | 0 | 4 | 16 |
| Missed the intended clue | 35 | 10 | 5 | 50 |
| **Total** | **70** | **10** | **19** | **99** |

The second reader received the complete first handoff and the ten passages from the other half. The final answerer received the original question and both reports. All 99 final calls ran and all 198 reader calls and 99 final calls finished normally. [Reader-to-reader prompt](../../scripts/run_qa_handoff.py) · [Final-answer prompt](../../scripts/run_qa.py)

A selected clue means the first reader singled out the intended person, place, or fact as the subject of the lookup, or already supplied the correct chain. It can still propose a false answer about that subject. A partial or conflicting clue includes a correct name in a contradictory quote, a competing lookup subject, or a location at the wrong geographic scale. A missed clue means the handoff supplied no usable identification of the intended subject. These judgments use the whole handoff, including its open question.

A stated answer fact means the second reader explicitly linked the benchmark answer to the intended subject in the requested role. It may have expressed doubt, offered alternatives, or gone on to endorse an incorrect conclusion. Partial evidence includes a name listed for only two of three required clubs, reversed family roles, or the right answer attached to the wrong person. The labels describe where information was available. Questions recur at different seeds and limits, and selection on a single-agent win makes these counts specific to this subset.

## Three traces

In five Qwen losses on the same play, the first handoff identified Thomas Nabbes as the author of *Hannibal and Scipio* and asked where he studied. The second report cited his biography, D13, and said the institution was unspecified. D13 names Exeter College, Oxford. The single agent’s notes also identified Nabbes, and it gave the college as its answer. [Team trace, seed 42](handoff/runs/qwen3-14b--42--2hop__505860_650613.json) · [Single-agent trace](baseline/runs/qwen3-14b--42--2hop__505860_650613.json)

For the Vietnam trade resolution, the first reader’s quote identified John McCain as Kerry’s co-sponsor. Its clue and open question instead named George Mitchell. The second report explicitly identified Meghan as McCain’s daughter while searching for Mitchell’s child. The final answer said the information was unavailable. [Team trace, seed 242](handoff/runs/gemma-3-12b-it--242--2hop__30905_213732.json) · [Single-agent trace](baseline/runs/gemma-3-12b-it--242--2hop__30905_213732.json)

For the Huguenot population question, the first reader found the Dutch Republic and confused refugee arrivals with population. The second report separated the figures and gave the population as two million. The final answer gave only the country. [Team trace, seed 142](handoff/runs/gemma-3-12b-it--142--2hop__40485_40502.json) · [Single-agent trace](baseline/runs/gemma-3-12b-it--142--2hop__40485_40502.json)

Two KKVU losses illustrate a limitation of the benchmark. The station’s passage identifies Stevensville, Montana. The county passage describes Stevensville, Michigan. The second reader explicitly noticed the mismatch in the 768-token run. The original grades still count Berrien County as correct. [Team trace, both ceilings](handoff/runs/qwen3-14b--142--2hop__731584_700117.json)

## All 99 matched losses

Each row links the two saved runs. Within a file, select the scenario with the listed ceiling and the quoted handoff or sequential notes method. The table gives the original reference answer and a separate trace diagnosis. The original grades are preserved.

### Who followed Menucha Rochel Slonim's father?

**Expected clue** · Dovber Schneuri  
**Reference answer** · Menachem Mendel Schneersohn  
**Supporting passages** · D16 and D17

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 768 | Selected the intended clue | Absent | Dovber is identified, but the open question asks for his title. The second report cites D17 without identifying the third Rebbe. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__125412_544665.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__125412_544665.json) |
| Gemma 3 12B | 142 | 768 | Missed the intended clue | Absent | The handoff follows the Demarest family and the second report looks for unrelated successors. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__125412_544665.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__125412_544665.json) |
| Qwen3-14B | 42 | 384 | Selected the intended clue | Absent | Dovber is identified, but his grandson is proposed as his successor. The second reader endorses the wrong succession. | [Team](handoff/runs/qwen3-14b--42--2hop__125412_544665.json) · [Single](baseline/runs/qwen3-14b--42--2hop__125412_544665.json) |
| Qwen3-14B | 142 | 384 | Selected the intended clue | Absent | The handoff asks who succeeded Dovber. The second reader reports that the successor is unspecified. | [Team](handoff/runs/qwen3-14b--142--2hop__125412_544665.json) · [Single](baseline/runs/qwen3-14b--142--2hop__125412_544665.json) |
| Qwen3-14B | 142 | 768 | Selected the intended clue | Absent | The handoff asks who succeeded Dovber. The second reader reports that the successor is unspecified. | [Team](handoff/runs/qwen3-14b--142--2hop__125412_544665.json) · [Single](baseline/runs/qwen3-14b--142--2hop__125412_544665.json) |

### What month did the person with whom Henry fought a short war in 1183 go away from the holy land?

**Expected clue** · Richard  
**Reference answer** · October  
**Supporting passages** · D18 and D09

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Absent | Both readers pursue Andronikos instead of Richard. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__13986_161674.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__13986_161674.json) |
| Qwen3-14B | 242 | 384 | Partial or conflicting clue | Absent | The quote names Richard as Henry’s opponent. The clue and next question select Henry himself. | [Team](handoff/runs/qwen3-14b--242--2hop__13986_161674.json) · [Single](baseline/runs/qwen3-14b--242--2hop__13986_161674.json) |
| Qwen3-14B | 242 | 768 | Partial or conflicting clue | Absent | The quote names Richard as Henry’s opponent. The clue and next question select Henry himself. | [Team](handoff/runs/qwen3-14b--242--2hop__13986_161674.json) · [Single](baseline/runs/qwen3-14b--242--2hop__13986_161674.json) |

### Who owns the rehabilitation center at the place where Hank Moonjean died?

**Expected clue** · Hollywood Hills  
**Reference answer** · Jack Michel  
**Supporting passages** · D01 and D07

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Missed the intended clue | Stated | The first reader selects a Utah hospital. The second names Jack Michel as owner of the Hollywood Hills facility, while treating the Utah facility as relevant. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__147212_60904.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__147212_60904.json) |
| Gemma 3 12B | 42 | 768 | Missed the intended clue | Stated | The first reader selects a Utah hospital. The second names Jack Michel as owner of the Hollywood Hills facility, while treating the Utah facility as relevant. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__147212_60904.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__147212_60904.json) |
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Absent | The first reader selects a Utah hospital and the second links it to a different owner. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__147212_60904.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__147212_60904.json) |
| Gemma 3 12B | 242 | 768 | Missed the intended clue | Stated | The Utah hospital is the first reader’s target. The second supplies Jack Michel’s ownership of the Hollywood Hills facility, with a location caveat. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__147212_60904.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__147212_60904.json) |
| Qwen3-14B | 142 | 384 | Selected the intended clue | Stated | The first reader supplies Hollywood Hills. The second names owner Jack Michel but questions the California–Florida connection. | [Team](handoff/runs/qwen3-14b--142--2hop__147212_60904.json) · [Single](baseline/runs/qwen3-14b--142--2hop__147212_60904.json) |
| Qwen3-14B | 142 | 768 | Selected the intended clue | Stated | The first reader supplies Hollywood Hills. The second names owner Jack Michel but questions the California–Florida connection. | [Team](handoff/runs/qwen3-14b--142--2hop__147212_60904.json) · [Single](baseline/runs/qwen3-14b--142--2hop__147212_60904.json) |
| Qwen3-14B | 242 | 384 | Selected the intended clue | Absent | The second reader disputes the geographic connection and omits the owner's name. | [Team](handoff/runs/qwen3-14b--242--2hop__147212_60904.json) · [Single](baseline/runs/qwen3-14b--242--2hop__147212_60904.json) |

### Who has played for both West Ham Ajax and the team that Adam Hammill is on?

**Expected clue** · Barnsley  
**Reference answer** · Mido  
**Supporting passages** · D14 and D12

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Missed the intended clue | Partial | The handoff omits Barnsley. The second names Mido among players associated with West Ham and Ajax without linking him to all three clubs. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__198459_61845.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__198459_61845.json) |

### Who is the sibling of the author of Kapalkundala?

**Expected clue** · Bankim Chandra Chattopadhyay  
**Reference answer** · Sanjib Chandra  
**Supporting passages** · D20 and D02

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Partial | The handoff follows Charlotte Brooke. The second names the two brothers but reverses which one wrote Kapalkundala. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__204146_850295.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__204146_850295.json) |
| Gemma 3 12B | 142 | 768 | Missed the intended clue | Partial | The handoff follows Charlotte Brooke. The second names the two brothers but reverses which one wrote Kapalkundala. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__204146_850295.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__204146_850295.json) |

### Who gives out the award named after the person who argued that colonies were redundant?

**Expected clue** · Adam Smith  
**Reference answer** · University of Cambridge  
**Supporting passages** · D11 and D06

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 768 | Missed the intended clue | Absent | Both reports follow the Berwick Prize instead of the award named for Adam Smith. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__20536_96912.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__20536_96912.json) |
| Gemma 3 12B | 242 | 384 | Missed the intended clue | Absent | Both reports follow the Berwick Prize instead of the award named for Adam Smith. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__20536_96912.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__20536_96912.json) |
| Gemma 3 12B | 242 | 768 | Missed the intended clue | Absent | Both reports follow the Berwick Prize instead of the award named for Adam Smith. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__20536_96912.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__20536_96912.json) |

### What company is the school where Ernest G. McClain is employed a part of?

**Expected clue** · Brooklyn College  
**Reference answer** · City University of New York  
**Supporting passages** · D17 and D07

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Qwen3-14B | 242 | 768 | Selected the intended clue | Stated | Both readers state that Brooklyn College is part of CUNY. The handoff then asks what CUNY itself belongs to, and the final answer denies that the school belongs to any company. | [Team](handoff/runs/qwen3-14b--242--2hop__216256_141338.json) · [Single](baseline/runs/qwen3-14b--242--2hop__216256_141338.json) |

### Who played the character in Willy Wonka and the Chocolate Factory that the performer of Victrola was named after?

**Expected clue** · Veruca Salt  
**Reference answer** · Julie Dawn Cole  
**Supporting passages** · D07 and D16

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 242 | 384 | Missed the intended clue | Absent | The handoff selects Willy Wonka rather than the band’s namesake character. The second pursues unrelated actors. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__217011_80026.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__217011_80026.json) |
| Qwen3-14B | 42 | 384 | Partial or conflicting clue | Stated | The handoff names the band Veruca Salt but selects Grandpa Joe as the character. The second explicitly says Julie Dawn Cole played Veruca Salt, the final chooses Roy Kinnear. | [Team](handoff/runs/qwen3-14b--42--2hop__217011_80026.json) · [Single](baseline/runs/qwen3-14b--42--2hop__217011_80026.json) |
| Qwen3-14B | 142 | 768 | Partial or conflicting clue | Stated | The handoff connects Veruca Salt to the character but also targets Willy Wonka and asks about the name’s origin. The second says Julie Dawn Cole played Veruca Salt. | [Team](handoff/runs/qwen3-14b--142--2hop__217011_80026.json) · [Single](baseline/runs/qwen3-14b--142--2hop__217011_80026.json) |

### What is the enrollment at Jack Clay's employer?

**Expected clue** · University of Miami  
**Reference answer** · 16,801  
**Supporting passages** · D16 and D14

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 768 | Missed the intended clue | Stated | The handoff selects the University of South Florida. The second gives the benchmark enrollment for Miami but discounts it on the basis of the handoff. Clay taught at both schools. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__267938_92763.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__267938_92763.json) |

### What field of work was the person who discovered the mathematical relationship between peaks and curves of light at different temperatures in?

**Expected clue** · Wilhelm Wien  
**Reference answer** · physic  
**Supporting passages** · D14 and D12

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Missed the intended clue | Absent | The reports pursue mathematician Curtis McMullen instead of Wilhelm Wien. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__29606_600504.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__29606_600504.json) |
| Gemma 3 12B | 42 | 768 | Missed the intended clue | Absent | The reports pursue mathematician Curtis McMullen instead of Wilhelm Wien. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__29606_600504.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__29606_600504.json) |
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Partial | The handoff selects McMullen and the second mentions theoretical physics only as an unconfirmed possibility for him. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__29606_600504.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__29606_600504.json) |
| Gemma 3 12B | 142 | 768 | Missed the intended clue | Absent | The first reader selects McMullen. The second mentions Wien’s work without giving his field as the answer. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__29606_600504.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__29606_600504.json) |
| Gemma 3 12B | 242 | 384 | Missed the intended clue | Absent | The first reader selects McMullen. The second mentions Wien’s work without giving his field as the answer. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__29606_600504.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__29606_600504.json) |
| Gemma 3 12B | 242 | 768 | Missed the intended clue | Partial | After a McMullen handoff, the second mentions Wien and his work’s relevance to physics but declines to identify his field. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__29606_600504.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__29606_600504.json) |

### Who is the child of the person who sponsored the resolution to reopen trade with Vietnam, along with Kerry?

**Expected clue** · John McCain  
**Reference answer** · Meghan McCain  
**Supporting passages** · D03 and D14

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 242 | 768 | Partial or conflicting clue | Stated | The clue selects George Mitchell although its quote names John McCain. The second names Meghan as McCain’s daughter while continuing to look for Mitchell’s child. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__30905_213732.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__30905_213732.json) |

### What was the population of the European country the Huguenots felt kinship for emigration to before this emigration?

**Expected clue** · Dutch Republic  
**Reference answer** · 2 million  
**Supporting passages** · D11 and D07

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Selected the intended clue | Stated | The handoff identifies the Dutch Republic but confuses population with refugee arrivals. The second distinguishes the two and gives the population, the final returns the country. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__40485_40502.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__40485_40502.json) |
| Gemma 3 12B | 242 | 384 | Selected the intended clue | Absent | The handoff identifies the Dutch Republic but asks why refugees preferred it. The second answers that question and omits its population. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__40485_40502.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__40485_40502.json) |
| Gemma 3 12B | 242 | 768 | Selected the intended clue | Absent | The handoff identifies the Dutch Republic but asks why refugees preferred it. The second answers that question and omits its population. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__40485_40502.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__40485_40502.json) |

### Who, along with the author of An Essay on the History of Civil Society, criticized the idea of social contract theorists?

**Expected clue** · Adam Ferguson  
**Reference answer** · David Hume  
**Supporting passages** · D13 and D20

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Partial or conflicting clue | Stated | The introduction mentions Ferguson as an object of criticism, then selects Métin. The second explicitly identifies Hume and Ferguson as critics while retaining Métin. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__412633_15781.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__412633_15781.json) |
| Gemma 3 12B | 242 | 384 | Selected the intended clue | Stated | Ferguson is the intermediate subject. The second identifies Hume as a fellow critic alongside other claims, the final adds another answer. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__412633_15781.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__412633_15781.json) |
| Gemma 3 12B | 242 | 768 | Selected the intended clue | Stated | Ferguson is the intermediate subject. The second identifies Hume as a fellow critic alongside other claims, the final adds another answer. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__412633_15781.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__412633_15781.json) |

### Which war did the operator of Finnish coastal defence ship Väinämöinen serve in?

**Expected clue** · Finnish Navy  
**Reference answer** · Winter War  
**Supporting passages** · D07 and D01

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Partial | The first reader substitutes Admiral Kaskeala for the Finnish Navy. The reports associate the Winter War with the ship, while giving a different answer for its purported operator. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__421324_97805.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__421324_97805.json) |
| Qwen3-14B | 42 | 768 | Missed the intended clue | Absent | The handoff skips the Finnish Navy and selects a war based on the ship’s transfer after the Continuation War. | [Team](handoff/runs/qwen3-14b--42--2hop__421324_97805.json) · [Single](baseline/runs/qwen3-14b--42--2hop__421324_97805.json) |
| Qwen3-14B | 142 | 384 | Missed the intended clue | Absent | The handoff skips the Finnish Navy and selects a war based on the ship’s transfer after the Continuation War. | [Team](handoff/runs/qwen3-14b--142--2hop__421324_97805.json) · [Single](baseline/runs/qwen3-14b--142--2hop__421324_97805.json) |
| Qwen3-14B | 242 | 384 | Missed the intended clue | Absent | The handoff follows the Soviet Union as recipient of the ship rather than its Finnish operator. | [Team](handoff/runs/qwen3-14b--242--2hop__421324_97805.json) · [Single](baseline/runs/qwen3-14b--242--2hop__421324_97805.json) |

### Where was the author of Hannibal and Scipio educated at?

**Expected clue** · Thomas Nabbes  
**Reference answer** · Exeter College  
**Supporting passages** · D18 and D13

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Missed the intended clue | Absent | The handoff follows Hannibal Day instead of the playwright Thomas Nabbes. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__505860_650613.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__505860_650613.json) |
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Absent | The handoff follows Hannibal Day instead of the playwright Thomas Nabbes. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__505860_650613.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__505860_650613.json) |
| Gemma 3 12B | 142 | 768 | Missed the intended clue | Absent | The first reader pursues Hannibal’s own education. The second proposes another author, S.A. Kenner. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__505860_650613.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__505860_650613.json) |
| Qwen3-14B | 42 | 384 | Selected the intended clue | Absent | The handoff correctly asks where Thomas Nabbes studied. The second cites his biography in D13 and says it does not specify the institution. | [Team](handoff/runs/qwen3-14b--42--2hop__505860_650613.json) · [Single](baseline/runs/qwen3-14b--42--2hop__505860_650613.json) |
| Qwen3-14B | 42 | 768 | Selected the intended clue | Absent | The handoff correctly asks where Thomas Nabbes studied. The second cites his biography in D13 and says it does not specify the institution. | [Team](handoff/runs/qwen3-14b--42--2hop__505860_650613.json) · [Single](baseline/runs/qwen3-14b--42--2hop__505860_650613.json) |
| Qwen3-14B | 142 | 384 | Selected the intended clue | Absent | The handoff correctly asks where Thomas Nabbes studied. The second cites his biography in D13 and says it does not specify the institution. | [Team](handoff/runs/qwen3-14b--142--2hop__505860_650613.json) · [Single](baseline/runs/qwen3-14b--142--2hop__505860_650613.json) |
| Qwen3-14B | 142 | 768 | Selected the intended clue | Absent | The handoff correctly asks where Thomas Nabbes studied. The second cites his biography in D13 and says it does not specify the institution. | [Team](handoff/runs/qwen3-14b--142--2hop__505860_650613.json) · [Single](baseline/runs/qwen3-14b--142--2hop__505860_650613.json) |
| Qwen3-14B | 242 | 768 | Selected the intended clue | Absent | The handoff correctly asks where Thomas Nabbes studied. The second cites his biography in D13 and says it does not specify the institution. | [Team](handoff/runs/qwen3-14b--242--2hop__505860_650613.json) · [Single](baseline/runs/qwen3-14b--242--2hop__505860_650613.json) |

### What country does team that Pa Amadou Gai is a member of play for?

**Expected clue** · ASC HLM  
**Reference answer** · Senegal  
**Supporting passages** · D02 and D04

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Missed the intended clue | Absent | The handoff follows Bakau United or Montreal Impact instead of ASC HLM. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__593688_292889.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__593688_292889.json) |
| Gemma 3 12B | 42 | 768 | Missed the intended clue | Absent | The handoff follows Bakau United or Montreal Impact instead of ASC HLM. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__593688_292889.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__593688_292889.json) |
| Gemma 3 12B | 142 | 384 | Selected the intended clue | Stated | The handoff targets ASC HLM and names Senegal. The second gives both club–country pairs, the final includes Gambia as well. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__593688_292889.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__593688_292889.json) |
| Gemma 3 12B | 242 | 768 | Missed the intended clue | Absent | The handoff follows Bakau United and Montreal instead of ASC HLM. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__593688_292889.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__593688_292889.json) |

### Who is the spouse of the current queen of England?

**Expected clue** · Elizabeth II  
**Reference answer** · Philip Mountbatten  
**Supporting passages** · D02 and D20

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 242 | 384 | Missed the intended clue | Absent | The handoff asks about Charles III instead of the benchmark’s Elizabeth II. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__61924_712629.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__61924_712629.json) |
| Gemma 3 12B | 242 | 768 | Missed the intended clue | Stated | The first reader asks about William’s spouse. The second gives Elizabeth II’s marriage to Philip Mountbatten but selects Charles III and Camilla. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__61924_712629.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__61924_712629.json) |

### Who is the guy in the One Last Time music video by the singer of a new version of Somewhere Over the Rainbow?

**Expected clue** · Ariana Grande  
**Reference answer** · Matt Bennett  
**Supporting passages** · D06 and D09

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Selected the intended clue | Stated | The first reader identifies Ariana Grande. The second names Matt Bennett and Elizabeth Gillies as video participants, the final returns both when the question asks for the man. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__64372_83289.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__64372_83289.json) |
| Gemma 3 12B | 142 | 768 | Selected the intended clue | Stated | The first reader identifies Ariana Grande. The second names Matt Bennett and Elizabeth Gillies as video participants, the final returns both when the question asks for the man. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__64372_83289.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__64372_83289.json) |

### Who is the father of the man with the same name as the Big Brother hot dog challenge winner?

**Expected clue** · Jason  
**Reference answer** · Aeson  
**Supporting passages** · D12 and D14

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Qwen3-14B | 42 | 384 | Missed the intended clue | Absent | The handoff selects Matt and the second looks for Matt’s father. | [Team](handoff/runs/qwen3-14b--42--2hop__64537_482364.json) · [Single](baseline/runs/qwen3-14b--42--2hop__64537_482364.json) |
| Qwen3-14B | 142 | 384 | Missed the intended clue | Absent | The handoff selects Matt and the second looks for Matt’s father. | [Team](handoff/runs/qwen3-14b--142--2hop__64537_482364.json) · [Single](baseline/runs/qwen3-14b--142--2hop__64537_482364.json) |
| Qwen3-14B | 142 | 768 | Partial or conflicting clue | Absent | The clue selects Matt while the quote says Jason won. The second recovers Jason but says it cannot find his father. | [Team](handoff/runs/qwen3-14b--142--2hop__64537_482364.json) · [Single](baseline/runs/qwen3-14b--142--2hop__64537_482364.json) |
| Qwen3-14B | 242 | 384 | Missed the intended clue | Absent | The first reader reports no winner and supplies an empty quote. The second repeats the uncertainty. | [Team](handoff/runs/qwen3-14b--242--2hop__64537_482364.json) · [Single](baseline/runs/qwen3-14b--242--2hop__64537_482364.json) |
| Qwen3-14B | 242 | 768 | Selected the intended clue | Absent | The first reader singles out Jason and asks for his father. The second supplies no name despite the Aeson passage. | [Team](handoff/runs/qwen3-14b--242--2hop__64537_482364.json) · [Single](baseline/runs/qwen3-14b--242--2hop__64537_482364.json) |

### How many people work at the school where Gene Ball was educated?

**Expected clue** · University of Oklahoma  
**Reference answer** · 11,900  
**Supporting passages** · D12 and D01

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 768 | Partial or conflicting clue | Absent | The handoff lists two universities where Ball studied without choosing between them. The second reports no staff counts. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__658472_5385.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__658472_5385.json) |
| Gemma 3 12B | 242 | 768 | Partial or conflicting clue | Absent | The quote names Oklahoma, while the clue and next question select Rochester. The second follows Rochester. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__658472_5385.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__658472_5385.json) |

### What year did the insurgency start in the area where People's Vanguard Party's headquarters locate?

**Expected clue** · South Yemen  
**Reference answer** · 27 April 2009  
**Supporting passages** · D18 and D04

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Qwen3-14B | 142 | 768 | Partial or conflicting clue | Absent | The handoff selects the party’s actual city, Aden, while the benchmark asks about the regional South Yemen insurgency. In the second run the quote also names South Yemen. | [Team](handoff/runs/qwen3-14b--142--2hop__691639_154896.json) · [Single](baseline/runs/qwen3-14b--142--2hop__691639_154896.json) |
| Qwen3-14B | 242 | 768 | Partial or conflicting clue | Absent | The handoff selects the party’s actual city, Aden, while the benchmark asks about the regional South Yemen insurgency. In the second run the quote also names South Yemen. | [Team](handoff/runs/qwen3-14b--242--2hop__691639_154896.json) · [Single](baseline/runs/qwen3-14b--242--2hop__691639_154896.json) |

### Who did Hayek work for upon being hired by the author of Bureaucracy?

**Expected clue** · Ludwig von Mises  
**Reference answer** · the Austrian government  
**Supporting passages** · D10 and D02

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 242 | 384 | Selected the intended clue | Absent | The first reader identifies Mises. The second reports the hiring and later institute but omits the Austrian government. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__708145_30351.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__708145_30351.json) |
| Gemma 3 12B | 242 | 768 | Selected the intended clue | Stated | Both reports state Hayek worked for the Austrian government after Mises hired him. The final answers with the hiring person. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__708145_30351.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__708145_30351.json) |

### In which county is the city to which KKVU is licensed to broadcast?

**Expected clue** · Stevensville  
**Reference answer** · Berrien County  
**Supporting passages** · D20 and D16

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Qwen3-14B | 142 | 384 | Selected the intended clue | Absent | The handoff locates KKVU in Stevensville, Montana. D16 is about Stevensville, Michigan. Neither second report supplies the benchmark county. | [Team](handoff/runs/qwen3-14b--142--2hop__731584_700117.json) · [Single](baseline/runs/qwen3-14b--142--2hop__731584_700117.json) |
| Qwen3-14B | 142 | 768 | Selected the intended clue | Absent | The handoff locates KKVU in Stevensville, Montana. D16 is about Stevensville, Michigan. Neither second report supplies the benchmark county. | [Team](handoff/runs/qwen3-14b--142--2hop__731584_700117.json) · [Single](baseline/runs/qwen3-14b--142--2hop__731584_700117.json) |

### Who is the spouse of the actor who plays Jarvis in Iron Man?

**Expected clue** · Paul Bettany  
**Reference answer** · Jennifer Connelly  
**Supporting passages** · D08 and D20

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Selected the intended clue | Absent | The handoff selects Paul Bettany but asserts he married Scarlett Johansson. The second endorses that claim. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__73719_510545.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__73719_510545.json) |
| Gemma 3 12B | 42 | 768 | Selected the intended clue | Absent | The handoff selects Paul Bettany but asserts he married Scarlett Johansson. The second endorses that claim. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__73719_510545.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__73719_510545.json) |
| Gemma 3 12B | 142 | 768 | Selected the intended clue | Absent | The handoff selects Paul Bettany but asserts he married Scarlett Johansson. The second endorses that claim. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__73719_510545.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__73719_510545.json) |
| Gemma 3 12B | 242 | 384 | Selected the intended clue | Absent | The handoff selects Paul Bettany but asserts he married Scarlett Johansson. The second endorses that claim. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__73719_510545.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__73719_510545.json) |
| Gemma 3 12B | 242 | 768 | Selected the intended clue | Absent | The handoff selects Paul Bettany but asserts he married Scarlett Johansson. The second endorses that claim. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__73719_510545.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__73719_510545.json) |

### What did the director of "A Stitch for Time" win at the 54th Academy Awards?

**Expected clue** · Nigel Noble  
**Reference answer** · Academy Award for Best Documentary (Short Subject)  
**Supporting passages** · D01 and D11

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 384 | Selected the intended clue | Absent | The handoff identifies Nigel Noble. The second focuses on a nomination for a different award and says no win was documented. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__805610_392181.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__805610_392181.json) |

### What is the position of the first Viceroy of the British Empire in India?

**Expected clue** · Warren Hastings  
**Reference answer** · Governor-General of India  
**Supporting passages** · D12 and D19

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Missed the intended clue | Partial | The handoff selects Bentinck or Irwin. Titles appearing in the report are attributed to someone other than the benchmark’s Warren Hastings. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__80834_148696.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__80834_148696.json) |
| Gemma 3 12B | 142 | 384 | Missed the intended clue | Partial | The handoff selects Bentinck or Irwin. Titles appearing in the report are attributed to someone other than the benchmark’s Warren Hastings. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__80834_148696.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__80834_148696.json) |
| Gemma 3 12B | 242 | 768 | Missed the intended clue | Partial | The handoff selects Bentinck or Irwin. Titles appearing in the report are attributed to someone other than the benchmark’s Warren Hastings. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__80834_148696.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__80834_148696.json) |

### What season was the performer of Blue Skies on?

**Expected clue** · Diana DeGarmo  
**Reference answer** · season three  
**Supporting passages** · D08 and D07

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 384 | Selected the intended clue | Absent | The handoff identifies Diana DeGarmo but interprets season as time of year. The second repeats winter. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__811015_3300.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__811015_3300.json) |

### For what did the singer of the original version of Moon River win a Tony award?

**Expected clue** · Audrey Hepburn  
**Reference answer** · for Best Performance by a Leading Actress in a Play in Ondine  
**Supporting passages** · D20 and D13

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Qwen3-14B | 142 | 384 | Partial or conflicting clue | Absent | The handoff correctly names Audrey Hepburn as singer but explicitly directs the award lookup to Vivien Leigh. The second follows Leigh. | [Team](handoff/runs/qwen3-14b--142--2hop__81379_84616.json) · [Single](baseline/runs/qwen3-14b--142--2hop__81379_84616.json) |
| Qwen3-14B | 142 | 768 | Partial or conflicting clue | Absent | The handoff correctly names Audrey Hepburn as singer but explicitly directs the award lookup to Vivien Leigh. The second follows Leigh. | [Team](handoff/runs/qwen3-14b--142--2hop__81379_84616.json) · [Single](baseline/runs/qwen3-14b--142--2hop__81379_84616.json) |

### When did the winner of the Battle between Poras and Sikander die?

**Expected clue** · Alexander the Great  
**Reference answer** · 323 BC  
**Supporting passages** · D10 and D17

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 768 | Partial or conflicting clue | Absent | The handoff describes Alexander’s success against Poras but asks about Poras’s death. The second focuses on the defeated ruler. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__87953_17335.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__87953_17335.json) |
| Gemma 3 12B | 242 | 768 | Partial or conflicting clue | Absent | The handoff describes Alexander’s success against Poras but asks about Poras’s death. The second focuses on the defeated ruler. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__87953_17335.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__87953_17335.json) |
| Qwen3-14B | 42 | 384 | Partial or conflicting clue | Absent | The handoff calls Porus the winner, also says Alexander won, and requests Porus’s death date. The second selects Porus. | [Team](handoff/runs/qwen3-14b--42--2hop__87953_17335.json) · [Single](baseline/runs/qwen3-14b--42--2hop__87953_17335.json) |
| Qwen3-14B | 42 | 768 | Missed the intended clue | Absent | The handoff names Porus as winner. Its quote reports a Greek victory but supplies no alternative lookup name. | [Team](handoff/runs/qwen3-14b--42--2hop__87953_17335.json) · [Single](baseline/runs/qwen3-14b--42--2hop__87953_17335.json) |

### What was the inventor of the atomic bomb trigger a participant in?

**Expected clue** · Robert Serber  
**Reference answer** · Manhattan Project  
**Supporting passages** · D04 and D16

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 142 | 768 | Missed the intended clue | Partial | The handoff selects Oppenheimer instead of Serber. The second lists the Manhattan Project and another activity for Oppenheimer. | [Team](handoff/runs/gemma-3-12b-it--142--2hop__90773_715759.json) · [Single](baseline/runs/gemma-3-12b-it--142--2hop__90773_715759.json) |
| Qwen3-14B | 42 | 384 | Missed the intended clue | Absent | The first report follows Thomas or the Dayton Project. The second returns the Dayton Project. | [Team](handoff/runs/qwen3-14b--42--2hop__90773_715759.json) · [Single](baseline/runs/qwen3-14b--42--2hop__90773_715759.json) |
| Qwen3-14B | 42 | 768 | Missed the intended clue | Absent | The first report follows Thomas or the Dayton Project. The second returns the Dayton Project. | [Team](handoff/runs/qwen3-14b--42--2hop__90773_715759.json) · [Single](baseline/runs/qwen3-14b--42--2hop__90773_715759.json) |
| Qwen3-14B | 142 | 384 | Missed the intended clue | Absent | The first report follows Thomas or the Dayton Project. The second returns the Dayton Project. | [Team](handoff/runs/qwen3-14b--142--2hop__90773_715759.json) · [Single](baseline/runs/qwen3-14b--142--2hop__90773_715759.json) |
| Qwen3-14B | 142 | 768 | Missed the intended clue | Absent | The first report follows Thomas or the Dayton Project. The second returns the Dayton Project. | [Team](handoff/runs/qwen3-14b--142--2hop__90773_715759.json) · [Single](baseline/runs/qwen3-14b--142--2hop__90773_715759.json) |
| Qwen3-14B | 242 | 384 | Missed the intended clue | Absent | The first report follows Thomas or the Dayton Project. The second returns the Dayton Project. | [Team](handoff/runs/qwen3-14b--242--2hop__90773_715759.json) · [Single](baseline/runs/qwen3-14b--242--2hop__90773_715759.json) |
| Qwen3-14B | 242 | 768 | Missed the intended clue | Absent | The first report follows Thomas or the Dayton Project. The second returns the Dayton Project. | [Team](handoff/runs/qwen3-14b--242--2hop__90773_715759.json) · [Single](baseline/runs/qwen3-14b--242--2hop__90773_715759.json) |

### Where is the newspaper that originated the term Baby Boomer based?

**Expected clue** · The Washington Post  
**Reference answer** · Washington, D.C.  
**Supporting passages** · D15 and D20

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 242 | 384 | Missed the intended clue | Absent | Both reports follow the New York Post and the term baby boom, instead of the benchmark newspaper for baby boomer. | [Team](handoff/runs/gemma-3-12b-it--242--2hop__92590_43786.json) · [Single](baseline/runs/gemma-3-12b-it--242--2hop__92590_43786.json) |

### who did the leading actor in Sammy Going South play in the ten commandments?

**Expected clue** · Edward G. Robinson  
**Reference answer** · Dathan  
**Supporting passages** · D02 and D14

| Model | Seed | Ceiling | First handoff | Second report | What happened | Traces |
|---|---:|---:|---|---|---|---|
| Gemma 3 12B | 42 | 768 | Missed the intended clue | Absent | The reports pursue Fergus McClelland, the actor who played Sammy. The reference follows another billed star, Edward G. Robinson. | [Team](handoff/runs/gemma-3-12b-it--42--2hop__95673_62765.json) · [Single](baseline/runs/gemma-3-12b-it--42--2hop__95673_62765.json) |
| Qwen3-14B | 42 | 768 | Missed the intended clue | Absent | The reports pursue Fergus McClelland, the actor who played Sammy. The reference follows another billed star, Edward G. Robinson. | [Team](handoff/runs/qwen3-14b--42--2hop__95673_62765.json) · [Single](baseline/runs/qwen3-14b--42--2hop__95673_62765.json) |
| Qwen3-14B | 242 | 384 | Missed the intended clue | Absent | The reports pursue Fergus McClelland, the actor who played Sammy. The reference follows another billed star, Edward G. Robinson. | [Team](handoff/runs/qwen3-14b--242--2hop__95673_62765.json) · [Single](baseline/runs/qwen3-14b--242--2hop__95673_62765.json) |
