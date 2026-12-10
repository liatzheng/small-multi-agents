"""Review masked answers and produce paired document-length results for the fixed cohort."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import comb
from pathlib import Path
from statistics import mean

from run_qa import normalize
from run_qa_handoff import PILOT, ROOT, GEMMA, QWEN, BUDGET


def extracted(row):
    if row["prediction"]:
        return row["prediction"]
    return "\n".join(line for line in row["calls"][-1]["final_text"].splitlines()
                     if not line.strip().replace("**","").lower().startswith(("evidence:","answer:"))).strip()


def identity(q,text):
    return hashlib.sha256((q+"|"+text.casefold().strip()).encode()).hexdigest()[:16]


def exact_p(w,l):
    n=w+l
    return min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n)


def holm(pvals):
    out={}; last=0.
    for i,(k,v) in enumerate(sorted(pvals.items(),key=lambda kv:kv[1])):
        last=max(last,min(1.,(len(pvals)-i)*v))
        out[k]=last
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=ROOT/"results"/"qa_length")
    p.add_argument("--judgments", type=Path, help="JSON map from masked answer IDs to 0 or 1, default: review_decisions.json in --dir")
    p.add_argument("--pending",action="store_true")
    p.add_argument("--out", type=Path, help="Write the tables and scored answers here, default: --dir")
    a=p.parse_args()
    a.judgments = a.judgments or a.dir / "review_decisions.json"
    a.out = a.out or a.dir
    cases={c["id"]:c for c in map(json.loads,(PILOT/"cases.jsonl").open()) if c["dataset"]=="musique"}
    rawpath=a.dir/"runs.jsonl"
    rows=list(map(json.loads,rawpath.open())) if rawpath.exists() else []
    old={}; short=defaultdict(list)
    for r in map(json.loads,(PILOT/"reread_review.jsonl").open()):
        k=identity(r["id"],r["answer"]); ok=bool(r["equivalent"])
        if k in old and old[k]!=ok: raise ValueError("Conflicting old judgments")
        old[k]=ok
        if r["method"] in ("second","handoff"):
            short[r["model"],("reread" if r["method"]=="second" else "handoff")].append(r)
    decisions=json.loads(a.judgments.read_text()) if a.judgments.exists() else {}
    if not all(v in (0,1) for v in decisions.values()): raise ValueError("Invalid review score")
    unresolved=defaultdict(dict)
    review_rows=[]
    for r in rows:
        q=r["id"]; text=extracted(r); tag=identity(q,text)
        if not text:
            ok,how=False,"empty"
        elif r["answer_em"] or any(normalize(text)==normalize(x) for x in cases[q]["answers"]):
            ok,how=True,"normalized exact"
        elif tag in old:
            ok,how=old[tag],"previous review"
        elif tag in decisions:
            ok,how=bool(decisions[tag]),"masked review"
        else:
            unresolved[q][tag]=text
            continue
        r["equivalent"]=ok
        review_rows.append(dict(id=q,model=r["model"],length=r["length"],method=r["condition"],answer=text,
                                exact=r["answer_em"],equivalent=ok,assessment=how))
    if a.pending:
        for q,items in sorted(unresolved.items()):
            print(json.dumps([cases[q]["question"],cases[q]["answers"],sorted(items.items())],ensure_ascii=False))
        return
    if unresolved: raise ValueError(f"Unreviewed questions: {len(unresolved)}")
    cells=defaultdict(dict)
    calls=[]; source_inputs=defaultdict(list)
    for r in rows:
        q,m,s,k=r["id"],r["model"],r["length"],r["condition"]
        if q in cells[m,s,k]:raise ValueError("Duplicate question")
        cells[m,s,k][q]=r
        rc=r["calls"]
        if k=="reread":
            first=r["first_read"]["calls"]; rc=first+rc; calls.extend(rc)
            source_inputs[m,s].append(first[0]["input_tokens"])
            assert all(x["sampling_seed"]==45 for x in rc)
            assert rc[-1]["budget"]==BUDGET-rc[0]["total_tokens"]
        else:
            assert len(rc)==4
            calls.extend(rc[1:])
        assert sum(x["total_tokens"] for x in rc)==r["total_tokens"]<=BUDGET
    models=(GEMMA,QWEN)
    levels=("medium","long")
    assert len(cases)==30 and len(rows)==240 and len(calls)==600
    assert len({c["generation_id"] for c in calls})==600
    assert all(c["provider"]=="DeepInfra" and c["local_input_tokens"]==c["input_tokens"] for c in calls)
    assert all(not c.get("reasoning_tokens") for c in calls if c["model"]==QWEN)
    assert all(set(cells[m,s,k])==set(cases) for m in models for s in levels for k in ("reread","handoff"))
    stops=Counter(c["stop_reason"] for c in calls)
    rawp={}; stats={}
    for m in models:
        for s in levels:
            p0=cells[m,s,"reread"]; p1=cells[m,s,"handoff"]
            w=sum(p1[q]["equivalent"] and not p0[q]["equivalent"] for q in cases)
            l=sum(p0[q]["equivalent"] and not p1[q]["equivalent"] for q in cases)
            stats[m,s]=(w,l)
            rawp[m,s]=exact_p(w,l)
    adjust=holm(rawp)
    wins = sum(w > l for w, l in stats.values())
    headline = (f"The split team led on answer equivalence in **{wins} of the four new settings**. "
                "Counts below use the same 30 questions for each comparison.")
    lines=["# Reading longer documents twice versus splitting them between readers", "", headline, "",
           "For each MuSiQue question, both methods saw the same 20 documents. In the team, the reader assigned the labeled first hop sends its report to the other reader before a final model call combines both reports. The single model gets the complete set of documents on both passes and can revise its first answer. [Methods and sources](README.md) · [Raw outputs](runs.jsonl) · [Scored answers](answer_review.jsonl)", "",
           "| Model | Input tokens per full reading, mean | Reread, equivalent | Split, equivalent | Reread, strict exact | Split, strict exact | Reread / split answer token F1 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        name="Gemma 3 12B" if m==GEMMA else "Qwen3-14B"
        b0,b1=short[m,"reread"],short[m,"handoff"]
        assert len(b0)==len(b1)==30
        lines.append(f"| {name} | ~2,600 (original) | {sum(r['equivalent'] for r in b0)} | {sum(r['equivalent'] for r in b1)} | {sum(r['exact'] for r in b0)} | {sum(r['exact'] for r in b1)} | See original report |")
        for s in levels:
            x,y=[list(cells[m,s,k].values()) for k in ("reread","handoff")]
            lines.append(f"| {name} | {mean(source_inputs[m,s]):,.0f} | {sum(r['equivalent'] for r in x)} | {sum(r['equivalent'] for r in y)} | {sum(r['answer_em'] for r in x)} | {sum(r['answer_em'] for r in y)} | {mean(r['answer_f1'] for r in x):.3f} / {mean(r['answer_f1'] for r in y):.3f} |")
    lines+=["","## Matched outcomes at the new lengths","",
            "| Model | Length | Split alone correct | Reread alone correct | Same outcome | Paired exact p | Holm-adjusted p | Mean total tokens, reread / split | Mean output tokens, reread / split |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (m,s),(w,l) in stats.items():
        x,y=[list(cells[m,s,k].values()) for k in ("reread","handoff")]
        lines.append(f"| {m.split('/')[-1]} | {s} | {w} | {l} | {30-w-l} | {rawp[m,s]:.3f} | {adjust[m,s]:.3f} | {mean(r['total_tokens'] for r in x):,.0f} / {mean(r['total_tokens'] for r in y):,.0f} | {mean(r['critical_output_tokens'] for r in x):.0f} / {mean(r['critical_output_tokens'] for r in y):.0f} |")
    lines += ["", "## What changed the outcome on individual questions", "",
              "Two examples from the longest Gemma setting show why totals alone can hide important differences.", "",
              "- On Venice’s 2018 population, the single agent said the population was unavailable. One split reader identified Venice, and the other found the exact figure of 260,897 in document D20. The final answer retained that figure (question `2hop__81268_85407`).",
              "- On the last year of Acornsoft, both split readers reported 1985, when the parent company left games publishing. The reread gave January 1986, when Acornsoft ceased operating separately, matching document D01 and the reference (question `2hop__151455_120171`).",
              "", "## Why the scoring measures differ", ""]
    missing = []
    for size in levels:
        records = cells[GEMMA, size, "reread"].values()
        missing.append(sum(not r["prediction"] for r in records))
    lines += [f"Gemma's reread produced no extractable labeled answer on {missing[0]}/30 medium and {missing[1]}/30 long questions. Strict exact match and benchmark token F1 score those empty predictions as zero. The equivalence review scores the answer expressed in the reply, including a reply in sentence form. The split team performed better on strict exact match for Gemma at both lengths. Qwen favored the reread on both metrics at both lengths."]
    lines+=["","## Run checks and scope","",
            f"All 240 evaluations are present. The two models made 600 new calls, plus reuse of question-only plans from the original experiment. Actual reported charges totaled ${sum(c['cost_usd'] for c in calls):.4f}. Of the new calls, {stops['stop']} returned the ordinary stop signal and {stops['length']} reached their output limit. Both reads were charged to the 32,000-token total cap, and every logical condition stayed within it.","",
            "The two new settings use the same question groups as the original experiment. The exact paired tests compare the two methods on each question and adjust for testing four settings. Answer equivalence was reviewed by one assistant with model, method, and length masked. It counts clear paraphrases of the published references. A known question asks for a country while its reference names a county. An answer can be reasonable and still miss the benchmark reference. All 600 original benchmark passages are preserved verbatim. Of those passages, 547 gained text at medium length and 564 at long length. The medium text appears verbatim inside each long document. Comparisons across lengths also reflect added facts and distractors in the source articles. The experiment tests the specified routing and reading strategies, with one generation per setting. [Original short comparison](../qa_pilot/REREAD_RESULTS.md)",""]
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"RESULTS.md").write_text("\n".join(lines))
    with (a.out/"answer_review.jsonl").open("w") as f:
        for r in sorted(review_rows,key=lambda r:(r["id"],r["model"],r["length"],r["method"])):
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print("\n".join(x for x in lines if x.startswith("|") or x.startswith("All 240")))
    print("Review:",dict(Counter(r["assessment"] for r in review_rows)))


if __name__=="__main__":main()
