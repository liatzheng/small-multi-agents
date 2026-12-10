"""Score second-report-only finals using the original matched reference judgments."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from run_qa_handoff import digest
from run_qa_replication import LIMITS_TO_TEST, MODELS, SEEDS, TOTAL, WINDOW
from run_qa_second_report import DEST, METHOD, PRIOR, STUDY
from score_qa_replication import interval, observations

METHODS = (METHOD, "saved_notes", "quoted", "sequential")
NAMES = ("Second report only", "Saved notes and second report", "Four-field team", "Single agent with notes")
MODEL_NAMES = dict(zip(MODELS, ("Gemma 3 12B","Qwen3-14B")))
SETTINGS = [(m,cap,z) for m in MODELS for cap in LIMITS_TO_TEST for z in SEEDS]


def graded_rows(path):
    return list(map(json.loads,(path/"answer_review.jsonl").read_text().splitlines()))


def compare(lookup, questions, settings, comparator):
    differences=[]
    wins=losses=0
    for question in questions:
        paired=[int(lookup[question,m,n,z][METHOD]["equivalent"])-int(lookup[question,m,n,z][comparator]["equivalent"])
                for m,n,z in settings]
        wins+=paired.count(1)
        losses+=paired.count(-1)
        differences.append(sum(paired)*len(SEEDS)/len(settings))
    lo,hi=interval(differences)
    delta=(wins-losses)*100/(len(questions)*len(settings))
    return delta,lo,hi,wins,losses


def audit(records,cases):
    expected={(q,m,n,z) for q in cases for m,n,z in SETTINGS}
    affordability={}
    used_ids=set()
    cost=0.0
    cut=0
    for row in records:
        q,model,seed=row["id"],row["model"],row["seed"]
        name=f"{model.split('/')[1]}--{seed}--{q}.json"
        prior_path=PRIOR/"runs"/name
        assert row["settings"]["prior_run"]==digest(prior_path)
        assert row["settings"]["code"]==digest(Path(__file__).with_name("run_qa_second_report.py"))
        prior=json.loads(prior_path.read_text())
        assert row["settings"]["baseline_settings"]==prior["settings"]["baseline_settings"]
        previous={s["limit"]:s for s in prior["scenarios"]}
        used=set()
        for s in row["scenarios"]:
            n=s["limit"]
            key=(q,model,n,seed)
            assert key not in affordability and s["method"]==METHOD
            old_trace=previous[n]["trace"]
            trace=s["trace"]
            assert trace[:3]==old_trace[:3] and len(trace)==4 and trace[-1]["stage"]=="answer"
            spent=sum(prior["calls"][t["signature"]]["total_tokens"] for t in trace[:3])
            assert spent==s["upstream_tokens"]
            inp=s["final_prompt_tokens"]
            allowance=min(128,WINDOW-inp,TOTAL-spent-inp)
            sig=trace[-1]["signature"]
            if sig is not None:
                used.add(sig)
                call=row["calls"][sig]
                assert inp==call["input_tokens"]==call["local_input_tokens"] and call["model"]==model
                assert call["provider"]=="DeepInfra" and call["sampling_seed"]==seed+3
                assert 0<=call["output_tokens"]<=call["max_tokens"]==allowance
                assert call["total_tokens"]==inp+call["output_tokens"]<=WINDOW
                spent+=call["total_tokens"]
                cut+=call["stop_reason"]=="length_limit"
            else:
                assert trace[-1]["required"]==inp and allowance<=0
            assert spent==s["tokens"]<=TOTAL
            old_final=old_trace[-1]["signature"]
            assert sig is not None or old_final is None
            affordability[key]=(old_final is not None,sig is not None)
        assert set(row["calls"])==used
        for call in row["calls"].values():
            assert call["generation_id"] not in used_ids
            used_ids.add(call["generation_id"])
            cost+=call["cost_usd"]
    assert set(affordability)==expected and len(records)==360
    return affordability,len(used_ids),cost,cut


def render(questions,lookup,affordability,paid,cost,cut):
    def correct(keys,method):
        return sum(lookup[k][method]["equivalent"] for k in keys)
    def subset(settings):
        return [(q,m,n,z) for q in questions for m,n,z in settings]
    all_keys=subset(SETTINGS)
    groups=defaultdict(list)
    for key,state in affordability.items():
        groups[state].append(key)
    lines=["# Sending only the second reader’s report to the final answerer","",
           "The plan, first-half notes and second reader’s full report were frozen within each matched setting. All three stages were charged at their original token counts. The new final saw the same question and the second reader’s report. [Protocol and reproduction](README.md) · [New graded answers](answer_review.jsonl)","",
           "| Final-answer policy | Correct / 720 | Accuracy | Strict exact / 720 | Mean total tokens |",
           "|---|---:|---:|---:|---:|"]
    for name,method in zip(NAMES,METHODS):
        c=correct(all_keys,method)
        exact=sum(lookup[k][method]["strict_em"] for k in all_keys)
        tokens=sum(lookup[k][method]["tokens"] for k in all_keys)/len(all_keys)
        lines.append(f"| {name} | {c} | {100*c/len(all_keys):.2f}% | {exact} | {tokens:,.0f} |")
    lines+=["","## Paired accuracy differences","",
            "Intervals are two-sided 95% bootstrap intervals over the 60 questions. Each resampled question retains all 12 settings.","",
            "| Second report only minus comparator | Difference, percentage points (95% interval) | New only correct | Comparator only correct |","|---|---:|---:|---:|"]
    for name,method in zip(NAMES[1:],METHODS[1:]):
        delta,lo,hi,w,l=compare(lookup,questions,SETTINGS,method)
        lines.append(f"| {name} | {delta:+.2f} ({lo:+.2f}, {hi:+.2f}) | {w} | {l} |")
        if method=="sequential":
            decision="met" if lo>-5 else "not established"
            lines+=["",f"Under the original five-percentage-point noninferiority margin, the criterion against the single agent was **{decision}**."]
    lines+=["","## Where the change in accuracy came from","",
            "| Could the final call fit? | Settings | Second report only correct | Both reports correct | Single agent correct | Net change from both reports |","|---|---:|---:|---:|---:|---:|"]
    for state,label in [((False,True),"Newly affordable"),((True,True),"Affordable with either prompt"),((False,False),"Skipped with either prompt")]:
        keys=groups[state]
        new,old,single=[correct(keys,m) for m in (METHOD,"saved_notes","sequential")]
        lines.append(f"| {label} | {len(keys)} | {new} | {old} | {single} | {new-old:+d} |")
    lines+=["","## Reader ceilings and final calls","",
            "| Model | Reader ceiling | Both reports skipped | Second report only skipped | New correct / 180 | Both reports correct / 180 | Single correct / 180 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for n in LIMITS_TO_TEST:
            keys=subset([(model,n,z) for z in SEEDS])
            skipped=[sum(not affordability[k][i] for k in keys) for i in (0,1)]
            nums=skipped+[correct(keys,m) for m in (METHOD,"saved_notes","sequential")]
            lines.append(f"| {MODEL_NAMES[model]} | {n} | "+" | ".join(map(str,nums))+" |")
    lines+=["","## By decoding seed","","Each accuracy cell gives the number correct out of 60.","",
            "| Model | Ceiling | Seed | Second report only | Both reports | Four-field team | Single agent |","|---|---:|---:|---:|---:|---:|---:|"]
    for m,n,z in SETTINGS:
        keys=subset([(m,n,z)])
        lines.append(f"| {MODEL_NAMES[m]} | {n} | {z} | "+" | ".join(str(correct(keys,method)) for method in METHODS)+" |")
    old_skipped=sum(not state[0] for state in affordability.values())
    new_skipped=sum(not state[1] for state in affordability.values())
    lines+=["","## Verification","",
            f"Final skips fell from {old_skipped} to {new_skipped} across 720 evaluations. The new final reached its output limit in {cut} evaluations. Identical requests within a model–question–seed pair could reuse a generation. The provider charged ${cost:.4f} for {paid} distinct final generations. The full logical budget was charged even for a cached response.","",
            "The intervention was motivated by earlier results on this cohort. The paired intervals describe variation across these 60 questions.",""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=DEST)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pending",action="store_true")
    args=parser.parse_args()
    cases={c["id"]:c for c in map(json.loads,gzip.open(STUDY/"baseline/cases.jsonl.gz","rt"))}
    decisions={}
    for folder in (STUDY,PRIOR,args.dir):
        path=folder/"review_decisions.json"
        if not path.exists():
            continue
        votes=json.loads(path.read_text())
        assert not set(decisions)&set(votes) and all(v in (0,1) for v in votes.values())
        decisions.update(votes)
    records=[json.loads(p.read_text()) for p in sorted((args.dir/"runs").glob("*.json"))]
    fresh,pending=observations(records,cases,decisions)
    if args.pending:
        for r in pending:
            c=cases[r["id"]]
            print(json.dumps(dict(**r,question=c["question"],gold=c["answers"]),ensure_ascii=False))
        return
    if pending:
        raise ValueError(f"{len(pending)} answers require review")
    meta=audit(records,cases)
    controls=[r for r in graded_rows(STUDY) if r["method"] in ("sequential","quoted")]
    lookup=defaultdict(dict)
    for r in fresh+graded_rows(PRIOR)+controls:
        key=r["id"],r["model"],r["limit"],r["seed"]
        assert r["method"] not in lookup[key]
        lookup[key][r["method"]]=r
    assert len(fresh)==len(lookup)==720 and all(set(row)==set(METHODS) for row in lookup.values())
    result=render(cases,lookup,*meta)
    out=args.out or args.dir
    out.mkdir(parents=True,exist_ok=True)
    (out/"RESULTS.md").write_text(result)
    (out/"answer_review.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in fresh))
    print(result)


if __name__=="__main__":
    main()
