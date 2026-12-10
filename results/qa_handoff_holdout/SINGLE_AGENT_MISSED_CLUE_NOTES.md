# What the single agent wrote in the 50 missed-clue runs

The earlier audit identified 50 matched runs across 19 fresh questions in which the split team’s first reader missed the expected intermediate clue, the team answered incorrectly, and the single agent earned credit. I reviewed the single agent’s saved first-half notes and final text and checked the supporting passages in its second batch. Both policies read the same two ten-document batches in the same order. [Original loss audit](FRESH_HANDOFF_LOSSES.md) · [Frozen passages](baseline/cases.jsonl.gz) · [Original grades](answer_review.jsonl) · [Single-agent prompt](../../scripts/run_qa_window.py)

| What was in the single agent’s first-half notes | Gemma 3 12B | Qwen3-14B | Total |
|---|---:|---:|---:|
| Selected the intended lookup subject or singled out its identifying fact | 26 | 6 | **32** |
| Retained the clue as an alternative, a conflicting lead, or an indirect reference | 4 | 1 | **5** |
| Gave no usable identification of the benchmark subject | 5 | 8 | **13** |

The five mixed cases were Miami in a list of five employers, an indirect mention of the Finnish Navy, Elizabeth II alongside Charles III, Robert Serber alongside Thomas, and Edward G. Robinson alongside Fergus McClelland. The final selected Miami and Serber. It gave both a correct and an incorrect spouse attribution in the royal case, omitted the ship operator, and assigned Robinson’s role to McClelland.

## The 13 runs whose notes missed the clue

| What the final call did | Runs | Evidence |
|---|---:|---|
| Gave an answer available only in the second-half passages | 2 | Both were Qwen on the same question. At seed 42 the notes selected Josh, the season winner. At seed 142 they left the hot dog challenge unresolved. Both finals said “Aeson” and cited D14, the only passage in either batch to name Aeson. It identifies him as Jason’s father. Neither final identified Jason as the challenge winner. |
| Gave the accepted answer while retaining a different intermediate subject | 4 | One final gave Mido but continued to name Maghull as the relevant club. Three gave the accepted office title while continuing to name Bentinck. The benchmark’s lookup subjects were Barnsley and Warren Hastings. |
| Gave an answer already present in the notes and omitted the intermediate subject | 7 | Six notes mentioned the Manhattan Project without identifying Serber. One listed both wars the Finnish ship served in while looking for an individual officer. The finals retained the project or wars and omitted the benchmark person or operator. |

The notes and final answer are the two observable single-agent outputs. A second-half passage can supply the answer even when the final never identifies the first-hop subject. These text labels describe the recorded evidence. Establishing whether a particular sentence in the notes caused the answer would require a controlled replay with altered notes.

## The 50 runs

The three tables quote a short excerpt from each first-half note with emphasis and whitespace normalized. Each raw trace contains the complete notes and final answer in the sequential scenario at the indicated ceiling. The topic names link the repeated seeds and ceilings to the same question.

### Clue selected in the notes

| Question topic | Model | Seed | Ceiling | Excerpt from first-half notes | Comparison with final answer |
|---|---|---:|---:|---|---|
| [Slonim’s father](baseline/runs/gemma-3-12b-it--142--2hop__125412_544665.json) | Gemma | 142 | 768 | “Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic dynasty.” | The notes ask for Dovber’s successor. The final names the third Rebbe. |
| [Henry’s opponent](baseline/runs/gemma-3-12b-it--142--2hop__13986_161674.json) | Gemma | 142 | 384 | “Mention of a short war between Henry the Young King and Richard in 1183 is an important clue.” | The final names Richard and gives October. D09 dates his departure. |
| [Moonjean’s residence](baseline/runs/gemma-3-12b-it--42--2hop__147212_60904.json) | Gemma | 42 | 384 | “Location of Death: Hollywood Hills” | The notes preserve the death location. The final gives owner Jack Michel from D07, which actually describes a Florida facility. |
| [Moonjean’s residence](baseline/runs/gemma-3-12b-it--42--2hop__147212_60904.json) | Gemma | 42 | 768 | “Hollywood Hills: Location of Hank Moonjean's death.” | The notes preserve the death location. The final gives owner Jack Michel from D07, which actually describes a Florida facility. |
| [Moonjean’s residence](baseline/runs/gemma-3-12b-it--142--2hop__147212_60904.json) | Gemma | 142 | 384 | “October 7, 2012, Hollywood Hills residence (D01).” | The notes preserve the death location. The final gives owner Jack Michel from D07, which actually describes a Florida facility. |
| [Moonjean’s residence](baseline/runs/gemma-3-12b-it--242--2hop__147212_60904.json) | Gemma | 242 | 768 | “Died October 7, 2012, at his Hollywood Hills residence (D01).” | The notes preserve the death location. The final gives owner Jack Michel from D07, which actually describes a Florida facility. |
| [Author of Kapalkundala](baseline/runs/gemma-3-12b-it--142--2hop__204146_850295.json) | Gemma | 142 | 384 | “Kapalkundala Author: Bankim Chandra Chattopadhyay” | The notes identify the author. The final identifies his brother Sanjib. |
| [Author of Kapalkundala](baseline/runs/gemma-3-12b-it--142--2hop__204146_850295.json) | Gemma | 142 | 768 | “Kapalkundala Author: Bankim Chandra Chattopadhyay” | The notes identify the author. The final identifies his brother Sanjib. |
| [Smith Prize](baseline/runs/gemma-3-12b-it--42--2hop__20536_96912.json) | Gemma | 42 | 768 | “Adam Smith: Argued colonies were redundant and advocated for free trade (D11).” | The notes identify Adam Smith. The final gives the University of Cambridge from D06. |
| [Smith Prize](baseline/runs/gemma-3-12b-it--242--2hop__20536_96912.json) | Gemma | 242 | 384 | “Identify who awards the prize named after Adam Smith.” | The notes identify Adam Smith. The final gives the University of Cambridge from D06. |
| [Smith Prize](baseline/runs/gemma-3-12b-it--242--2hop__20536_96912.json) | Gemma | 242 | 768 | “Need to find an award named after Adam Smith.” | The notes identify Adam Smith. The final gives the University of Cambridge from D06. |
| [Victrola performer](baseline/runs/gemma-3-12b-it--242--2hop__217011_80026.json) | Gemma | 242 | 384 | “Need to identify if the band/song "Veruca Salt" (from D07) is related to a character” | The notes prioritize Veruca Salt as the lookup and also list Julie Dawn Cole among the cast. The final explicitly links Cole to that role. |
| [Wien’s law](baseline/runs/gemma-3-12b-it--42--2hop__29606_600504.json) | Gemma | 42 | 384 | “Wien's displacement law (1893) which describes the mathematical relationship between peaks of curves at different temperatures.” | The notes flag Wien or his named displacement law as the question-specific lead. The final gives physics. |
| [Wien’s law](baseline/runs/gemma-3-12b-it--42--2hop__29606_600504.json) | Gemma | 42 | 768 | “Wien: (1893) - Wien's displacement law. Very promising candidate” | The notes flag Wien or his named displacement law as the question-specific lead. The final gives physics. |
| [Wien’s law](baseline/runs/gemma-3-12b-it--142--2hop__29606_600504.json) | Gemma | 142 | 384 | “Wien: Important because of Wien's Displacement Law. Need to find out who he was.” | The notes flag Wien or his named displacement law as the question-specific lead. The final gives physics. |
| [Wien’s law](baseline/runs/gemma-3-12b-it--142--2hop__29606_600504.json) | Gemma | 142 | 768 | “Wilhelm Wien: Mentioned in [D14] as discovering Wien's displacement law (1893)” | The notes flag Wien or his named displacement law as the question-specific lead. The final gives physics. |
| [Wien’s law](baseline/runs/gemma-3-12b-it--242--2hop__29606_600504.json) | Gemma | 242 | 384 | “Wien's displacement law relates peak wavelengths to temperature.” | The notes flag Wien or his named displacement law as the question-specific lead. The final gives physics. |
| [Wien’s law](baseline/runs/gemma-3-12b-it--242--2hop__29606_600504.json) | Gemma | 242 | 768 | “It also references the work of Wilhelm Wien, who discovered this relationship.” | The notes flag Wien or his named displacement law as the question-specific lead. The final gives physics. |
| [Finnish ship operator](baseline/runs/qwen3-14b--142--2hop__421324_97805.json) | Qwen | 142 | 384 | “Operator: Finnish Navy.” | The notes identify the Navy and already give both wars. The final repeats the wars. |
| [Finnish ship operator](baseline/runs/qwen3-14b--242--2hop__421324_97805.json) | Qwen | 242 | 384 | “The operator of the ship, likely the Finnish Navy” | The notes identify the Navy and already give both wars. The final repeats the wars. |
| [Hannibal and Scipio](baseline/runs/gemma-3-12b-it--42--2hop__505860_650613.json) | Gemma | 42 | 384 | “Thomas Nabbes: Author of Hannibal and Scipio” | The notes identify Nabbes as author. The final gives Exeter College from D13. |
| [Hannibal and Scipio](baseline/runs/gemma-3-12b-it--142--2hop__505860_650613.json) | Gemma | 142 | 384 | “Author: Thomas Nabbes.” | The notes identify Nabbes as author. The final gives Exeter College from D13. |
| [Hannibal and Scipio](baseline/runs/gemma-3-12b-it--142--2hop__505860_650613.json) | Gemma | 142 | 768 | “Play written by Thomas Nabbes.” | The notes identify Nabbes as author. The final gives Exeter College from D13. |
| [Gai’s club](baseline/runs/gemma-3-12b-it--42--2hop__593688_292889.json) | Gemma | 42 | 384 | “Current Team: ASC HLM (D02).” | The notes identify both the club and Senegal. The final retains them. |
| [Gai’s club](baseline/runs/gemma-3-12b-it--42--2hop__593688_292889.json) | Gemma | 42 | 768 | “Therefore, my likely answer is Senegal.” | The notes identify both the club and Senegal. The final retains them. |
| [Gai’s club](baseline/runs/gemma-3-12b-it--242--2hop__593688_292889.json) | Gemma | 242 | 768 | “Current Team: ASC HLM (Senegal Premier League)” | The notes identify both the club and Senegal. The final retains them. |
| [Royal spouse](baseline/runs/gemma-3-12b-it--242--2hop__61924_712629.json) | Gemma | 242 | 768 | “This is the current queen. I need to find her spouse.” | The notes explicitly select Elizabeth II in the benchmark’s historical framing. D20 names her husband, whom the final gives. |
| [Hot dog challenge](baseline/runs/qwen3-14b--242--2hop__64537_482364.json) | Qwen | 242 | 384 | “The winner of this challenge was Jason” | The notes distinguish Jason from the season winner and ask for Jason’s father. The final gives Aeson from D14. |
| [Winner at Hydaspes](baseline/runs/qwen3-14b--42--2hop__87953_17335.json) | Qwen | 42 | 768 | “The winner of the battle was Alexander the Great” | The notes name Alexander and volunteer 323 BC as prior knowledge. The final repeats the date. |
| [Baby boomer newspaper](baseline/runs/gemma-3-12b-it--242--2hop__92590_43786.json) | Gemma | 242 | 384 | “first used in a January 23, 1970 article in The Washington Post” | The notes identify the newspaper. The final gives Washington, D.C. |
| [Sammy Going South](baseline/runs/qwen3-14b--42--2hop__95673_62765.json) | Qwen | 42 | 768 | “the leading actor in "Sammy Going South" is Edward G. Robinson.” | The notes select Robinson but discuss the 1923 film. The final correctly gives his role as Dathan in the 1956 film. |
| [Sammy Going South](baseline/runs/qwen3-14b--242--2hop__95673_62765.json) | Qwen | 242 | 384 | “The leading actor in "Sammy Going South" is Edward G. Robinson” | The notes select Robinson but discuss the 1923 film. The final correctly gives his role as Dathan in the 1956 film. |

### Clue retained with uncertainty or conflict

| Question topic | Model | Seed | Ceiling | Excerpt from first-half notes | Comparison with final answer |
|---|---|---:|---:|---|---|
| [Jack Clay’s employer](baseline/runs/gemma-3-12b-it--42--2hop__267938_92763.json) | Gemma | 42 | 768 | “University of Miami: Need to research enrollment numbers around 1957-1961.” | Miami is one of five employers retained. The final selects it and uses the enrollment in D14. Its extra claim dating enrollment to Clay’s employment is unsupported by the cited table. |
| [Finnish ship operator](baseline/runs/qwen3-14b--42--2hop__421324_97805.json) | Qwen | 42 | 768 | “Sister ship of the Finnish Navy's flagship.” | The notes mention the Navy through a sister ship and already list both wars. The final gives the wars without naming the operator. |
| [Royal spouse](baseline/runs/gemma-3-12b-it--242--2hop__61924_712629.json) | Gemma | 242 | 384 | “King Charles III: Current Sovereign (since 2022), son of Elizabeth II” | The notes list Elizabeth II alongside Charles III. The final names Philip Mountbatten as Elizabeth’s spouse and also pairs him incorrectly with Charles. |
| [Serber’s project](baseline/runs/gemma-3-12b-it--142--2hop__90773_715759.json) | Gemma | 142 | 768 | “Robert Serber” | The notes list Serber in the relevant historical role but also call Thomas a strong contender. The final explicitly selects Serber and cites D16, his second-half biography. |
| [Sammy Going South](baseline/runs/gemma-3-12b-it--42--2hop__95673_62765.json) | Gemma | 42 | 768 | “Edward G. Robinson also stars.” | The notes label Fergus McClelland the lead but propose looking up Robinson. D14 links Robinson to Dathan. The final assigns Dathan to McClelland and receives answer credit. |

### Clue missing from the notes

| Question topic | Model | Seed | Ceiling | Excerpt from first-half notes | Comparison with final answer |
|---|---|---:|---:|---|---|
| [Hammill’s team](baseline/runs/gemma-3-12b-it--42--2hop__198459_61845.json) | Gemma | 42 | 384 | “Maghull: Adam Hammill's current team.” | The final gives Mido while still linking him to Maghull. D12 links Mido to Barnsley, the benchmark team. |
| [Finnish ship operator](baseline/runs/gemma-3-12b-it--142--2hop__421324_97805.json) | Gemma | 142 | 384 | “looking for a Finnish naval officer or crew member” | The notes seek an individual and already list both wars. The final repeats the two wars without naming the Finnish Navy. |
| [Hot dog challenge](baseline/runs/qwen3-14b--42--2hop__64537_482364.json) | Qwen | 42 | 384 | “Josh's father: Not directly mentioned in the documents, so uncertain.” | The notes select Josh or leave the challenge unresolved. The final gives only Aeson and cites D14, which names Jason as his son. It never says who won the challenge. |
| [Hot dog challenge](baseline/runs/qwen3-14b--142--2hop__64537_482364.json) | Qwen | 142 | 384 | “No direct link between a "hot dog challenge winner" and a Big Brother winner or any other person is established.” | The notes select Josh or leave the challenge unresolved. The final gives only Aeson and cites D14, which names Jason as his son. It never says who won the challenge. |
| [Governor-General](baseline/runs/gemma-3-12b-it--42--2hop__80834_148696.json) | Gemma | 42 | 384 | “Lord William Bentinck: First Governor-General of India (1835).” | The expected title is already in the notes. The final attributes it to Bentinck and never identifies the benchmark person, Warren Hastings. |
| [Governor-General](baseline/runs/gemma-3-12b-it--142--2hop__80834_148696.json) | Gemma | 142 | 384 | “Lord William Bentinck: First Governor General of India (1835).” | The expected title is already in the notes. The final attributes it to Bentinck and never identifies the benchmark person, Warren Hastings. |
| [Governor-General](baseline/runs/gemma-3-12b-it--242--2hop__80834_148696.json) | Gemma | 242 | 768 | “Lord William Bentinck: First Governor General (1835).” | The expected title is already in the notes. The final attributes it to Bentinck and never identifies the benchmark person, Warren Hastings. |
| [Serber’s project](baseline/runs/qwen3-14b--42--2hop__90773_715759.json) | Qwen | 42 | 384 | “This project was part of the Manhattan Project” | The notes already contain the Manhattan Project without identifying Robert Serber. The final gives the project without naming Serber. |
| [Serber’s project](baseline/runs/qwen3-14b--42--2hop__90773_715759.json) | Qwen | 42 | 768 | “Thomas was involved with the Manhattan Project” | The notes already contain the Manhattan Project without identifying Robert Serber. The final gives the project without naming Serber. |
| [Serber’s project](baseline/runs/qwen3-14b--142--2hop__90773_715759.json) | Qwen | 142 | 384 | “Richard Feynman: He was a physicist at Los Alamos during the Manhattan Project” | The notes already contain the Manhattan Project without identifying Robert Serber. The final gives the project without naming Serber. |
| [Serber’s project](baseline/runs/qwen3-14b--142--2hop__90773_715759.json) | Qwen | 142 | 768 | “Dunning's work was part of the Manhattan Project” | The notes already contain the Manhattan Project without identifying Robert Serber. The final gives the project without naming Serber. |
| [Serber’s project](baseline/runs/qwen3-14b--242--2hop__90773_715759.json) | Qwen | 242 | 384 | “The Dayton Project was part of the Manhattan Project” | The notes already contain the Manhattan Project without identifying Robert Serber. The final gives the project without naming Serber. |
| [Serber’s project](baseline/runs/qwen3-14b--242--2hop__90773_715759.json) | Qwen | 242 | 768 | “Richard Feynman was involved in the Manhattan Project at Los Alamos” | The notes already contain the Manhattan Project without identifying Robert Serber. The final gives the project without naming Serber. |
