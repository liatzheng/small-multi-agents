"""Score the fixed replication cohort and test paired differences at the question level."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import random
from statistics import mean

from run_qa import answer_score, normalize, parse
from run_qa_handoff import GEMMA, digest
from run_qa_replication import DEST, LIMITS_TO_TEST, METHODS, MODELS, SEEDS, TOTAL, WINDOW
from score_qa_length import extracted, holm, identity


def cluster_test(differences):
    """Exact two-sided sign-flip p-value on integer sums of matched seed differences."""
    dist = Counter({0:1})
    for d in differences:
        if d:
            nxt = Counter()
            for v,n in dist.items():
                nxt[v+d] += n
                nxt[v-d] += n
            dist = nxt
    observed = abs(sum(differences))
    return sum(n for v,n in dist.items() if abs(v)>=observed)/sum(dist.values())


def interval(differences):
    rng = random.Random(79307)
    scale = 100/(len(differences)*len(SEEDS))
    samples = sorted(scale*sum(rng.choices(differences,k=len(differences))) for _ in range(20000))
    def quantile(p):
        index = (len(samples)-1)*p
        lo = math.floor(index)
        return samples[lo]+(index-lo)*(samples[math.ceil(index)]-samples[lo])
    return quantile(.025),quantile(.975)


def observations(records, cases, decisions):
    rows = []
    pending = {}
    for r in records:
        q = r["id"]
        for s in r["scenarios"]:
            sig = s["trace"][-1]["signature"]
            raw = r["calls"][sig]["final_text"] if sig else ""
            pred, _, _ = parse(raw)
            text = extracted(dict(prediction=pred,calls=[dict(final_text=raw)]))
            key = identity(q,text)
            refs = cases[q]["answers"]
            em,f1 = answer_score(pred,refs)
            if not text:
                ok,source = False,"empty"
            elif em or any(normalize(text)==normalize(ref) for ref in refs):
                ok,source = True,"normalized exact"
            elif key in decisions:
                ok,source = bool(decisions[key]),"masked review"
            else:
                pending[key] = dict(id=q,key=key,text=text)
                continue
            rows.append(dict(id=q,model=r["model"],seed=r["seed"],limit=s["limit"],method=s["method"],
                             answer=text,equivalent=ok,assessment=source,strict_em=em,
                             token_f1=f1,has_answer_label=bool(pred),tokens=s["tokens"]))
    return rows,sorted(pending.values(),key=lambda r:(r["id"],r["key"]))


def validate(records,cases,data_hash):
    expected = {(q,m,seed) for q in cases for m in MODELS for seed in SEEDS}
    assert {(r["id"],r["model"],r["seed"]) for r in records}==expected and len(records)==len(expected)==360
    ids = set()
    cost = 0
    logical = 0
    skipped = 0
    truncations = Counter()
    expected_code = digest(Path(__file__).with_name("run_qa_replication.py"))
    for r in records:
        settings = r["settings"]
        assert settings["window"]==WINDOW and settings["budget"]==TOTAL
        assert settings["corpus"]==data_hash and settings["code"]==expected_code
        assert len(r["scenarios"])==4
        assert {(s["limit"],s["method"]) for s in r["scenarios"]}=={(n,k) for n in LIMITS_TO_TEST for k in METHODS}
        for c in r["calls"].values():
            assert c["generation_id"] not in ids and c["model"]==r["model"] and c["provider"]=="DeepInfra"
            ids.add(c["generation_id"])
            cost += c["cost_usd"]
        used_calls = set()
        for s in r["scenarios"]:
            spent = 0
            assert len(s["trace"])==(2 if s["method"]=="sequential" else 4) and s["trace"][-1]["stage"]=="answer"
            for event in s["trace"]:
                sig = event["signature"]
                logical += 1
                if sig is None:
                    assert event["required"]>=min(WINDOW,TOTAL-spent)
                    skipped += 1
                    truncations[r["model"],s["limit"],s["method"],"skipped_"+event["stage"]] += 1
                    continue
                used_calls.add(sig)
                c = r["calls"][sig]
                limit = s["limit"] if event["stage"].startswith("reader_") else 128
                assert c["input_tokens"]==c["local_input_tokens"]
                assert c["max_tokens"]==min(limit,WINDOW-c["input_tokens"],TOTAL-spent-c["input_tokens"])
                assert c["total_tokens"]==c["input_tokens"]+c["output_tokens"]<=WINDOW
                assert 0<=c["output_tokens"]<=c["max_tokens"]
                spent += c["total_tokens"]
                if c["stop_reason"]!="stop":
                    truncations[r["model"],s["limit"],s["method"],"final" if event["stage"]=="answer" else "intermediate"] += 1
            assert spent==s["tokens"]<=TOTAL
        assert used_calls==set(r["calls"])
    return len(ids),logical,cost,skipped,truncations


def render(records,cases,rows,data_hash):
    count,logical,cost,skipped,cut = validate(records,cases,data_hash)
    assert len(rows)==1440
    lookup = {(r["id"],r["model"],r["limit"],r["seed"],r["method"]):r for r in rows}
    assert len(lookup)==len(rows)
    groups = {}
    allp = {}
    for m in MODELS:
        for n in LIMITS_TO_TEST:
            by_question = [[int(lookup[q,m,n,z,"split"]["equivalent"])-int(lookup[q,m,n,z,"sequential"]["equivalent"])
                            for z in SEEDS] for q in cases]
            diffs = [sum(d) for d in by_question]
            allp[m,n] = cluster_test(diffs)
            groups[m,n] = (by_question,diffs,interval(diffs))
    adjusted = holm(allp)
    def name(m):
        return "Gemma 3 12B" if m==GEMMA else "Qwen3-14B"
    def p_text(value):
        return f"{value:.4f}" if value>=.0001 else "<0.0001"
    lines = ["# Does splitting consistently beat one agent taking notes?", "",
             "The same 60 fresh MuSiQue questions were tested at all three seeds. Counts in the first table are correct out of 60. Every policy had a 7,168-token context per call and 14,000 tokens across its calls. [Design and scoring](README.md) · [Reviewed answers](answer_review.jsonl) · [Raw calls](runs/)", "",
             "| Model | Note/report limit | Seed | Single with notes | Split | Split only correct | Single only correct | Strict exact single / split |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for (m,n),(by_question,diffs,ci) in groups.items():
        for i,seed in enumerate(SEEDS):
            single = sum(lookup[q,m,n,seed,"sequential"]["equivalent"] for q in cases)
            team = sum(lookup[q,m,n,seed,"split"]["equivalent"] for q in cases)
            w = sum(d[i]==1 for d in by_question)
            l = sum(d[i]==-1 for d in by_question)
            assert team-single==w-l
            exact = " / ".join(str(sum(lookup[q,m,n,seed,k]["strict_em"] for q in cases)) for k in METHODS)
            lines.append(f"| {name(m)} | {n} | {seed} | {single} | {team} | {w} | {l} | {exact} |")
    lines+=["", "## Across seeds, paired by question","",
            "The difference is split accuracy minus single-agent accuracy in percentage points. The 95% intervals resample questions with all three seeds kept together. The exact sign-flip tests also keep each question's seeds together. The four adjusted p-values account for testing both note limits on both models.","",
            "| Model | Note limit | Single mean accuracy | Split mean accuracy | Difference (95% interval), pp | Seeds split led / tied / lost | Exact p | Holm p | Consistent split lead |",
            "|---|---:|---:|---:|---:|---|---:|---:|---|"]
    wins_total = 0
    for (m,n),(by_question,diffs,ci) in groups.items():
        def accuracy(k):
            return 100*mean(lookup[q,m,n,z,k]["equivalent"] for q in cases for z in SEEDS)
        seed_diffs = [sum(d[i] for d in by_question) for i in range(len(SEEDS))]
        w,t,l = (sum(d>0 for d in seed_diffs),sum(d==0 for d in seed_diffs),sum(d<0 for d in seed_diffs))
        passed = w==len(SEEDS) and adjusted[m,n]<.05
        wins_total += passed
        lines.append(f"| {name(m)} | {n} | {accuracy('sequential'):.1f}% | {accuracy('split'):.1f}% | "
                     f"{100*mean(diffs)/3:+.1f} ({ci[0]:+.1f}, {ci[1]:+.1f}) | {w} / {t} / {l} | {p_text(allp[m,n])} | {p_text(adjusted[m,n])} | {'yes' if passed else 'no'} |")
    seed_leads = sum(sum(d[i] for d in bq)<0 for bq,_,_ in groups.values() for i in range(len(SEEDS)))
    lines[2:2] = [f"On reference-equivalent answers, the single agent led in **{seed_leads} of 12** individual seed comparisons. **{wins_total} of four model–allowance settings met the prespecified consistency criterion.**",""]
    lines += ["","## Question-level repeatability and resource use","",
              "An always-exclusive win means that only that method was correct on the same question at all three seeds. Token counts are mean total inputs and outputs per question and run. Intermediate truncations include plans, notes and reader reports. Outputs are scored as received.","",
              "| Model | Note limit | Always-exclusive split / single questions | Mean tokens single / split | Strict exact single / split, out of 180 | Mean token F1 single / split | Intermediate truncations single / split | Final truncations single / split | Unaffordable final calls single / split |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (m,n),(bq,diffs,ci) in groups.items():
        single,split = ([r for r in rows if r["model"]==m and r["limit"]==n and r["method"]==k] for k in METHODS)
        def cutoff(stage):
            return " / ".join(str(cut[m,n,k,stage]) for k in METHODS)
        lines.append(f"| {name(m)} | {n} | {diffs.count(3)} / {diffs.count(-3)} | {mean(r['tokens'] for r in single):,.0f} / {mean(r['tokens'] for r in split):,.0f} | {sum(r['strict_em'] for r in single)} / {sum(r['strict_em'] for r in split)} | {mean(r['token_f1'] for r in single):.3f} / {mean(r['token_f1'] for r in split):.3f} | {cutoff('intermediate')} | {cutoff('final')} | {cutoff('skipped_answer')} |")
    lines += ["", "## The same questions across seeds and note allowances", "",
              "For each model, these counts require the same policy to be the only correct one on a given question at all three seeds **and** at both note limits (six paired observations per question). They are descriptive counts on this fixed sample.", "",
              "| Model | Always split only | Always single only | Other questions |",
              "|---|---:|---:|---:|"]
    for m in MODELS:
        vectors=[[int(lookup[q,m,n,z,"split"]["equivalent"])-int(lookup[q,m,n,z,"sequential"]["equivalent"])
                  for n in LIMITS_TO_TEST for z in SEEDS] for q in cases]
        win=sum(all(d==1 for d in v) for v in vectors)
        loss=sum(all(d==-1 for d in v) for v in vectors)
        lines.append(f"| {name(m)} | {win} | {loss} | {len(cases)-win-loss} |")
    lines += ["","## Audit","",
              f"The run contains all 360 question–model–seed combinations and 1,440 policy evaluations. The {logical:,} logical calls used {count:,} distinct provider generations and {skipped} unaffordable stages. OpenRouter reported ${cost:.4f} in charges. Every used call's provider token counts and remaining allowance were verified. Identical requests reused across note limits counted against each policy's own budget.","",
              "Answers were reviewed by one assistant against the supplied references with method, model, seed and allowance hidden. Strict exact match also requires the benchmark’s expected answer format. Three sampled decoding seeds provide limited evidence about other seeds, models or datasets.",""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=DEST)
    p.add_argument("--out",type=Path)
    p.add_argument("--pending",action="store_true",help="Output unique answers and references, with conditions hidden")
    a=p.parse_args()
    corpus = a.dir/"cases.jsonl.gz"
    cases = {r["id"]:r for r in map(json.loads,gzip.open(corpus,"rt"))}
    records = [json.loads(f.read_text()) for f in sorted((a.dir/"runs").glob("*.json"))]
    path = a.dir/"review_decisions.json"
    decisions = json.loads(path.read_text()) if path.exists() else {}
    assert all(v in (0,1) for v in decisions.values())
    rows,pending = observations(records,cases,decisions)
    if a.pending:
        for item in pending:
            c=cases[item["id"]]
            print(json.dumps(dict(**item,question=c["question"],gold=c["answers"]),ensure_ascii=False))
        return
    if pending:
        raise ValueError(f"{len(pending)} predictions require masked review")
    out=a.out or a.dir
    out.mkdir(exist_ok=True,parents=True)
    report=render(records,cases,rows,digest(corpus))
    (out/"RESULTS.md").write_text(report)
    with (out/"answer_review.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(report)


if __name__=="__main__":
    main()
