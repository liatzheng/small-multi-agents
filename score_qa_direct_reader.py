"""Score direct-reader outcomes against the two matched control policies."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean

from run_qa_direct_reader import DEST, METHOD, PRIOR, STUDY
from run_qa_handoff import digest
from run_qa_replication import LIMITS_TO_TEST, MODELS, SEEDS, TOTAL, WINDOW
from run_qa_second_report import DEST as REPORT
from score_qa_replication import interval, observations
from score_qa_second_report import graded_rows, MODEL_NAMES

NAMES = {METHOD:"Direct reader", "second_report":"Second report only", "sequential":"Single with notes"}


def audit(records, cases):
    expected = {(q,m,cap,z) for q in cases for m in MODELS for cap in LIMITS_TO_TEST for z in SEEDS}
    checked, generations = set(), set()
    stats = Counter()
    for record in records:
        q,m,z = record["id"],record["model"],record["seed"]
        path = PRIOR/"runs"/f"{m.split('/')[1]}--{z}--{q}.json"
        assert record["settings"]["prior_run"] == digest(path)
        assert record["settings"]["code"] == digest(Path(__file__).with_name("run_qa_direct_reader.py"))
        prior = json.loads(path.read_text())
        assert record["settings"]["baseline_settings"] == prior["settings"]["baseline_settings"]
        assert record["settings"]["saved_notes_code"] == prior["settings"]["intervention_code"]
        old = {s["limit"]:s for s in prior["scenarios"]}
        used = set()
        for s in record["scenarios"]:
            cap = s["limit"]
            key = (q,m,cap,z)
            assert key not in checked and s["method"] == METHOD
            checked.add(key)
            trace = s["trace"]
            assert len(trace)==3 and trace[:2]==old[cap]["trace"][:2] and trace[2]["stage"]=="answer"
            upstream = sum(prior["calls"][e["signature"]]["total_tokens"] for e in trace[:2])
            assert upstream == s["upstream_tokens"]
            inp = s["answer_prompt_tokens"]
            allowance = min(128, WINDOW-inp, TOTAL-upstream-inp)
            sig = trace[-1]["signature"]
            stats["reduced"] += allowance < 128
            if sig is None:
                assert allowance<=0 and trace[-1]["required"]==inp and s["tokens"]==upstream
                stats["skips"] += 1
            else:
                used.add(sig)
                c = record["calls"][sig]
                assert c["model"]==m and c["provider"]=="DeepInfra" and c["sampling_seed"]==z+3
                assert c["local_input_tokens"]==c["input_tokens"]==inp
                assert c["max_tokens"]==allowance and 0<=c["output_tokens"]<=allowance
                assert c["total_tokens"]==inp+c["output_tokens"]<=WINDOW
                assert c["stop_reason"] in ("stop","length_limit") and not c["reasoning_tokens"]
                assert s["tokens"]==upstream+c["total_tokens"]<=TOTAL
                stats["cut"] += c["stop_reason"]=="length_limit"
        assert set(record["calls"])==used
        for c in record["calls"].values():
            assert c["generation_id"] not in generations
            generations.add(c["generation_id"])
            stats["cost"] += c["cost_usd"]
    assert checked==expected and len(checked)==720 and len(records)==360
    stats["generations"] = len(generations)
    return stats


def summarize(rows_by_method, cases, stats):
    def correct(method, keys):
        return sum(rows_by_method[method][k]["equivalent"] for k in keys)
    def keys_for(model, cap, seed):
        return [(q,model,cap,seed) for q in cases]
    keys = list(rows_by_method[METHOD])
    lines = ["# Direct answers from the second reader","",
             "All three policies use the same 60 fresh MuSiQue questions and 12 settings per question. The direct reader sees the frozen team plan, saved first-half notes and the remaining ten passages. The single agent sees its saved notes and those same passages. [Protocol and reproduction](README.md) · [Graded answers](answer_review.jsonl)","",
             "| Policy | Correct / 720 | Accuracy | Strict exact matches | Mean total tokens |",
             "|---|---:|---:|---:|---:|"]
    for method,name in NAMES.items():
        rows = rows_by_method[method].values()
        num = correct(method, keys)
        lines.append(f"| {name} | {num} | {100*num/len(keys):.2f}% | {sum(r['strict_em'] for r in rows)} | {mean(r['tokens'] for r in rows):,.0f} |")
    lines += ["","| Direct reader minus comparator | Difference in percentage points (paired 95% interval) | Direct only correct | Comparator only correct |",
              "|---|---:|---:|---:|"]
    for comparator in ("second_report","sequential"):
        diff = {k:int(rows_by_method[METHOD][k]["equivalent"])-int(rows_by_method[comparator][k]["equivalent"]) for k in keys}
        by_question = [sum(d for k,d in diff.items() if k[0]==q)/12*len(SEEDS) for q in cases]
        low,high = interval(by_question)
        if comparator=="sequential":
            criterion = "met" if low > -5 else "not established"
        lines.append(f"| {NAMES[comparator]} | {100*mean(diff.values()):+.2f} ({low:+.2f}, {high:+.2f}) | {sum(d==1 for d in diff.values())} | {sum(d==-1 for d in diff.values())} |")
    losses=[k for k in keys if rows_by_method["sequential"][k]["equivalent"] and not rows_by_method["second_report"][k]["equivalent"]]
    lines += ["",f"The prespecified five-point noninferiority criterion against the single agent was **{criterion}**. Intervals resample all 12 settings of each question together (20,000 draws). This follow-up uses questions previously examined in the handoff audits.",
              "",f"The direct reader recovered {correct(METHOD,losses)} of the {len(losses)} settings where the single agent had been right and the second-report-only team wrong.",
              "","## By model, first-half note ceiling and decoding seed","",
              "Each entry is correct out of 60.","","| Model | Note ceiling | Seed | Direct reader | Second report only | Single with notes |",
              "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for cap in LIMITS_TO_TEST:
            for seed in SEEDS:
                ks=keys_for(model,cap,seed)
                counts = " | ".join(str(correct(m,ks)) for m in NAMES)
                lines.append(f"| {MODEL_NAMES[model]} | {cap} | {seed} | {counts} |")
    lines += ["","## Token accounting","",
              f"Across 720 settings the direct policy skipped {stats['skips']} answer calls. In {stats['reduced']} settings the remaining window or total budget reduced the 128-token output allowance. The answer reached its output ceiling in {stats['cut']} settings. The provider recorded {stats['generations']} distinct direct-answer generations costing ${stats['cost']:.4f}. Logical token totals charge the frozen plan and notes plus the direct answer on every evaluation.",""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=DEST)
    p.add_argument("--out",type=Path)
    p.add_argument("--pending",action="store_true")
    args=p.parse_args()
    cases={c["id"]:c for c in map(json.loads,gzip.open(STUDY/"baseline/cases.jsonl.gz","rt"))}
    records=[json.loads(f.read_text()) for f in sorted((args.dir/"runs").glob("*.json"))]
    stats=audit(records,cases)
    decisions={}
    for directory in (STUDY,PRIOR,REPORT,args.dir):
        path=directory/"review_decisions.json"
        if path.exists():
            more=json.loads(path.read_text())
            assert not (set(more)&set(decisions)) and all(v in (0,1) for v in more.values())
            decisions.update(more)
    fresh,pending=observations(records,cases,decisions)
    if args.pending:
        for item in pending:
            case=cases[item["id"]]
            print(json.dumps(dict(**item,question=case["question"],gold=case["answers"]),ensure_ascii=False))
        return
    if pending:
        raise ValueError(f"{len(pending)} distinct answers still require review")
    lookup={m:{} for m in NAMES}
    controls=graded_rows(REPORT)+[r for r in graded_rows(STUDY) if r["method"]=="sequential"]
    for r in fresh+controls:
        k=(r["id"],r["model"],r["limit"],r["seed"])
        method=r["method"]
        assert k not in lookup[method]
        lookup[method][k]=r
    assert len(fresh)==720 and all(set(v)==set(lookup[METHOD]) for v in lookup.values())
    result=summarize(lookup,cases,stats)
    out=args.out or args.dir
    out.mkdir(parents=True,exist_ok=True)
    (out/"RESULTS.md").write_text(result)
    (out/"answer_review.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in fresh))
    print(result)


if __name__=="__main__":
    main()
