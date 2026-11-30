"""Grade the saved-notes intervention and compare all matched held-out runs."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from run_qa_saved_notes import DEST, STUDY
from run_qa_replication import MODELS, SEEDS, LIMITS_TO_TEST, TOTAL, WINDOW
from run_qa_handoff import digest
from score_qa_length import holm
from score_qa_replication import cluster_test, interval, observations

NAMES = {"saved_notes":"Saved-notes team", "quoted":"Four-field team", "sequential":"Single with notes"}
MODELNAMES = dict(zip(MODELS, ("Gemma 3 12B", "Qwen3-14B")))
SETTINGS = [(m,n,z) for m in MODELS for n in LIMITS_TO_TEST for z in SEEDS]


def audit(records, cases, study):
    keys = {(q, m, z) for q in cases for m in MODELS for z in SEEDS}
    assert len(records) == len(keys) and {(r["id"],r["model"],r["seed"]) for r in records}==keys
    counts = Counter()
    paid = set()
    missed_final = set()
    cost = 0.
    for r in records:
        path = study/"baseline"/"runs"/f"{r['model'].split('/')[1]}--{r['seed']}--{r['id']}.json"
        base = json.loads(path.read_text())
        assert r["settings"]["baseline_run"] == digest(path)
        assert r["settings"]["baseline_settings"] == base["settings"]
        assert r["settings"]["intervention_code"]==digest(Path(__file__).with_name("run_qa_saved_notes.py"))
        quoted = json.loads((study/"handoff"/"runs"/path.name).read_text())
        quoted_traces = {s["limit"]:s["trace"] for s in quoted["scenarios"]}
        controls = {(s["method"],s["limit"]):s for s in base["scenarios"]}
        used, reused = set(), set()
        assert sorted(s["limit"] for s in r["scenarios"])==sorted(LIMITS_TO_TEST)
        for s in r["scenarios"]:
            cap=s["limit"]
            tr=s["trace"]
            c=cases[r["id"]]
            source=next(i for i,g in enumerate(c["layouts"]["split"]) if c["support"][0] in g)
            assert s["method"]=="saved_notes"
            assert [t["stage"] for t in tr]==["plan",f"reader_{source}",f"reader_{1-source}","answer"]
            assert tr[:2]==[controls["split",cap]["trace"][0],controls["sequential",cap]["trace"][0]]
            previous=quoted_traces[cap]
            assert previous[0]==tr[0]
            counts["four_field_note_tokens"]+=quoted["calls"][previous[1]["signature"]]["output_tokens"]
            counts["four_field_skipped_final"]+=previous[-1]["signature"] is None
            counts["saved_note_tokens"]+=r["calls"][tr[1]["signature"]]["output_tokens"]
            if tr[-1]["signature"] is None:
                missed_final.add((r["id"],r["model"],cap,r["seed"]))
            balance=TOTAL
            for i,t in enumerate(tr):
                stage=t["stage"]
                sig=t["signature"]
                if sig is None:
                    assert i>=2 and t["required"]>=min(balance,WINDOW)
                    counts["skipped_"+stage]+=1
                    continue
                used.add(sig)
                call=r["calls"][sig]
                it,ot=call["input_tokens"],call["output_tokens"]
                if i<2:
                    assert call==base["calls"][sig]
                    reused.add(sig)
                assert it==call["local_input_tokens"]
                assert call["model"]==r["model"] and call["provider"]=="DeepInfra"
                assert call["max_tokens"]==min(cap if stage.startswith("reader_") else 128,WINDOW-it,balance-it)
                assert 0<=ot<=call["max_tokens"] and it+ot==call["total_tokens"]<=WINDOW
                balance-=it+ot
                if call["stop_reason"]!="stop":
                    counts["truncated_"+("final" if i==3 else "second" if i==2 else "cached")]+=1
            assert s["tokens"]==TOTAL-balance and balance>=0
        assert used==set(r["calls"]) and reused==set(r["reused"])
        for sig in used-reused:
            call=r["calls"][sig]
            assert call["generation_id"] not in paid
            paid.add(call["generation_id"])
            cost+=call["cost_usd"]
    return counts,len(paid),cost,missed_final


def compare(scores, cases, settings, comparator):
    differences=[]
    wins=losses=0
    for q in cases:
        diff = [int(scores[q,m,n,z,"saved_notes"]["equivalent"])-int(scores[q,m,n,z,comparator]["equivalent"])
                for m,n,z in settings]
        wins+=diff.count(1)
        losses+=diff.count(-1)
        differences.append(sum(diff))
    scale=len(SEEDS)/len(settings)
    lo,hi=interval([d*scale for d in differences])
    return (100*(wins-losses)/(len(cases)*len(settings)),lo,hi,wins,losses,differences)


def render(cases, scores, meta):
    def total(method, group, field="equivalent"):
        return sum(scores[q,m,n,z,method][field] for q in cases for m,n,z in group)
    def cell(method, group):
        return str(total(method,group))
    lines=["# Using the single agent’s notes as the team handoff","",
           "All three methods are paired on question, model, seed, and reader ceiling. Accuracy uses the original reference-equivalence rubric. The paired 95% intervals resample all twelve settings together within each of the 60 questions. [Design and reproduction](README.md) · [New graded answers](answer_review.jsonl)","",
           "| Policy | Correct | Accuracy | Strict exact matches | Mean total tokens |","|---|---:|---:|---:|---:|"]
    for method,name in NAMES.items():
        number=total(method,SETTINGS)
        lines.append(f"| {name} | {number}/720 | {100*number/720:.1f}% | {total(method,SETTINGS,'strict_em')} | {total(method,SETTINGS,'tokens')/720:,.0f} |")
    lines+=["","## Paired differences","","| Saved-notes team minus comparator | Difference in percentage points (95% interval) | Saved-notes team only correct | Comparator only correct |","|---|---:|---:|---:|"]
    for comparator in ("quoted","sequential"):
        d,lo,hi,w,l,_=compare(scores,cases,SETTINGS,comparator)
        lines.append(f"| {NAMES[comparator]} | {d:+.1f} ({lo:+.1f}, {hi:+.1f}) | {w} | {l} |")
        if comparator=="sequential":
            decision="met" if lo > -5 else "not established"
            lines+=["",f"The original five-point noninferiority criterion against the single agent was **{decision}**. The lower endpoint must exceed −5 percentage points."]
    lines+=["","## By model and reader ceiling","",
            "| Model | Ceiling | Saved-notes team / 180 | Four-field team / 180 | Single / 180 |","|---|---:|---:|---:|---:|"]
    tests={}
    comparisons={}
    for m in MODELS:
        for n in LIMITS_TO_TEST:
            group=[s for s in SETTINGS if s[:2]==(m,n)]
            lines.append(f"| {MODELNAMES[m]} | {n} | "+" | ".join(cell(k,group) for k in NAMES)+" |")
            for k in ("quoted","sequential"):
                stats=compare(scores,cases,group,k)
                tests[m,n,k]=cluster_test(stats[-1])
                comparisons[m,n,k]=stats
    adj=holm(tests)
    lines+=["","| Model | Ceiling | Comparator | Difference in points (95% interval) | Holm-adjusted p |","|---|---:|---|---:|---:|"]
    for (m,n,k),(d,lo,hi,*_) in comparisons.items():
        lines.append(f"| {MODELNAMES[m]} | {n} | {NAMES[k]} | {d:+.1f} ({lo:+.1f}, {hi:+.1f}) | {adj[m,n,k]:.4f} |")
    lines+=["","## By decoding seed","","Counts are correct out of 60.","",
            "| Model | Ceiling | Seed | Saved-notes team | Four-field team | Single |","|---|---:|---:|---:|---:|"]
    for m,n,z in SETTINGS:
        lines.append(f"| {MODELNAMES[m]} | {n} | {z} | "+" | ".join(cell(k,[(m,n,z)]) for k in NAMES)+" |")
    lines+=["","## Previously matched outcomes","",
            "| Single agent | Four-field team | Saved-notes team correct | Saved-notes team wrong |","|---|---|---:|---:|"]
    counts=Counter(tuple(bool(scores[q,m,n,z,k]["equivalent"]) for k in ("sequential","quoted","saved_notes"))
                   for q in cases for m,n,z in SETTINGS)
    for single,team in [(True,False),(False,True),(True,True),(False,False)]:
        lines.append(f"| {'Correct' if single else 'Wrong'} | {'Correct' if team else 'Wrong'} | {counts[single,team,True]} | {counts[single,team,False]} |")
    cut,paid,cost,missed_final=meta
    missed_control={k:sum(scores[key+(k,)]["equivalent"] for key in missed_final) for k in ("quoted","sequential")}
    lines+=["","## Token and call audit","",
            f"All 720 evaluations charged the exact matching paid-for plan and notes at their recorded token counts. There were {paid:,} distinct new provider generations, costing ${cost:.4f}. The 7,168-token window and the 14,000-token total applied to each run. {cut['skipped_answer']} final calls exceeded the available input budget. {cut['truncated_final']} final answers and {cut['truncated_second']} second-reader reports reached their output allowance.","",
            f"The saved notes averaged {cut['saved_note_tokens']/720:.1f} output tokens. The four-field handoffs averaged {cut['four_field_note_tokens']/720:.1f}. The four-field team could not afford a final call in {cut['four_field_skipped_final']} of 720 settings. Within the {len(missed_final)} settings where the saved-notes team could not afford its final call, the four-field team was correct {missed_control['quoted']} times and the single agent was correct {missed_control['sequential']} times. Of the saved-notes team’s skipped final calls, {sum(k[2]==384 for k in missed_final)} were at the 384-token ceiling and {sum(k[2]==768 for k in missed_final)} at 768.","",
            "The intervention was selected after inspecting errors on these same 60 questions. Repeated seeds and ceilings do not add independent questions.",""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=DEST)
    p.add_argument("--study",type=Path,default=STUDY)
    p.add_argument("--out",type=Path)
    p.add_argument("--pending",action="store_true")
    args=p.parse_args()
    cases={c["id"]:c for c in map(json.loads,gzip.open(args.study/"baseline/cases.jsonl.gz","rt"))}
    assert len(cases)==60
    records=[json.loads(f.read_text()) for f in sorted((args.dir/"runs").glob("*.json"))]
    decisions=json.loads((args.study/"review_decisions.json").read_text())
    local=args.dir/"review_decisions.json"
    if local.exists():
        extra=json.loads(local.read_text())
        assert not set(extra)&set(decisions) and all(v in (0,1) for v in extra.values())
        decisions.update(extra)
    rows,pending=observations(records,cases,decisions)
    if args.pending:
        for r in pending:
            c=cases[r["id"]]
            print(json.dumps(dict(**r,question=c["question"],gold=c["answers"]),ensure_ascii=False))
        return
    if pending:
        raise ValueError(f"{len(pending)} unique answers still require review")
    meta=audit(records,cases,args.study)
    controls=[r for r in map(json.loads,(args.study/"answer_review.jsonl").open()) if r["method"] in ("quoted","sequential")]
    lookup={(r["id"],r["model"],r["limit"],r["seed"],r["method"]):r for r in rows+controls}
    assert len(rows)==720 and len(lookup)==2160
    report=render(cases,lookup,meta)
    out=args.out or args.dir
    out.mkdir(exist_ok=True,parents=True)
    (out/"RESULTS.md").write_text(report)
    (out/"answer_review.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows))
    print(report)


if __name__=="__main__":
    main()
