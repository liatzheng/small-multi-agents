"""Score budget-constrained QA, check metering, and produce the paired tables offline."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from run_qa import normalize, parse
from run_qa_budget import BUDGETS, DATA, LIMITS
from run_qa_handoff import GEMMA, QWEN, PILOT, ROOT, digest
from score_qa_length import exact_p, extracted, holm, identity


def prior_judgments():
    labels = {}
    for path in (PILOT/"reread_review.jsonl", DATA.parent/"answer_review.jsonl"):
        for r in map(json.loads, path.open()):
            k = identity(r["id"], r["answer"])
            ok = bool(r["equivalent"])
            if k in labels and labels[k] != ok:
                raise ValueError("Conflicting historical scores")
            labels[k] = ok
    return labels


def matched(rows, comparator):
    wins = sum(r["split"] and not r[comparator] for r in rows)
    losses = sum(r[comparator] and not r["split"] for r in rows)
    return wins, losses


def check_trace(r, s, method):
    used = 0
    for event in s[method+"_calls"]:
        sig = event["generation"]
        if not sig:
            assert event["stop_reason"]=="prompt_too_long"
            assert event["required_input_tokens"] >= s["cap"]-used
            continue
        c = r["generations"][sig]
        assert c["input_tokens"] == c["local_input_tokens"]
        assert c["max_tokens"] == min(LIMITS[event["stage"]],s["cap"]-used-c["input_tokens"])
        assert c["total_tokens"] == c["input_tokens"]+c["output_tokens"]
        assert 0 <= c["output_tokens"] <= c["max_tokens"]
        assert c["provider"]=="DeepInfra" and c["model"]==r["model"]
        used += c["total_tokens"]
    assert used == s[method+"_tokens"] <= s["cap"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=ROOT/"results"/"qa_budget")
    p.add_argument("--pending", action="store_true", help="Show new answers masked for review")
    a = p.parse_args()
    with gzip.open(DATA, "rt") as f:
        cases = {r["id"]:r for r in map(json.loads,f) if r["length"]=="long"}
    historical = prior_judgments()
    decision_path = a.dir/"review_decisions.json"
    decisions = json.loads(decision_path.read_text()) if decision_path.exists() else {}
    assert all(v in (0,1) for v in decisions.values())
    records = [json.loads(path.read_text()) for path in sorted((a.dir/"runs").glob("*.json"))]
    pending = defaultdict(dict)
    rows = []
    audit = []
    calls = []
    for r in records:
        case = cases[r["id"]]
        calls.extend(r["generations"].values())
        for s in r["scenarios"]:
            reviewed = {}
            for label, obs in s["scores"].items():
                prediction, _, _ = parse(obs["text"])
                text = extracted({"prediction":prediction, "calls":[{"final_text":obs["text"]}]})
                tag = identity(r["id"],text)
                if not text:
                    ok, source = False, "empty"
                elif obs["strict_em"] or any(normalize(text)==normalize(ref) for ref in case["answers"]):
                    ok, source = True, "exact"
                elif tag in historical:
                    ok, source = historical[tag], "prior review"
                elif tag in decisions:
                    ok, source = bool(decisions[tag]), "masked review"
                else:
                    pending[r["id"]][tag] = text
                    continue
                reviewed[label] = ok
                audit.append(dict(id=r["id"], model=r["model"], cap=s["cap"], method=label,
                                  answer=text, equivalent=ok, assessment=source,
                                  strict_em=obs["strict_em"], token_f1=obs["token_f1"]))
            if a.pending or len(reviewed)!=3:
                continue
            for method in ("single","split"):
                check_trace(r,s,method)
            ids = s["review_ids"]
            assert ids == [k for k in case["documents"] if k in set(ids)]
            full = len(ids)==len(case["documents"])
            rows.append(dict(id=r["id"], model=r["model"], cap=s["cap"], **reviewed,
                             full_only=reviewed["single"] if full else reviewed["draft"],
                             documents=len(ids), full=full, both=set(case["support"]).issubset(ids),
                             single_tokens=s["single_tokens"], split_tokens=s["split_tokens"],
                             single_em=s["scores"]["single"]["strict_em"], split_em=s["scores"]["split"]["strict_em"],
                             single_f1=s["scores"]["single"]["token_f1"], split_f1=s["scores"]["split"]["token_f1"]))
    if a.pending:
        for q,batch in sorted(pending.items()):
            print(json.dumps([cases[q]["question"],cases[q]["answers"],sorted(batch.items())],ensure_ascii=False))
        return
    if pending:
        raise ValueError("Some new predictions still need review with --pending")
    assert len(records)==60 and len(rows)==240
    assert len({(r["id"],r["model"],r["cap"]) for r in rows})==240
    assert len({c["generation_id"] for c in calls})==len(calls)
    assert all(not c["reasoning_tokens"] for c in calls if c["model"]==QWEN)
    data_hash = digest(DATA)
    assert all(r["data_sha256"]==data_hash for r in records)
    groups = {(m,b):[r for r in rows if r["model"]==m and r["cap"]==b]
              for m in (GEMMA,QWEN) for b in BUDGETS}
    assert all(len(g)==30 for g in groups.values())
    pvals = {k:exact_p(*matched(g,"single")) for k,g in groups.items()}
    adjusted = holm({k:v for k,v in pvals.items() if k[1]!=max(BUDGETS)})
    names = {GEMMA:"Gemma 3 12B",QWEN:"Qwen3-14B"}
    lines = ["# Does splitting win when a second full reading exceeds the budget?", "",
             "All scores count correct answers out of the same 30 questions. Each budget includes every model input and output. The single agent with selective rereading always gets one full pass and a chance to revise with whatever evidence still fits. The full-reads-only control returns the first draft when two complete passes would exceed the cap. [Protocol](README.md) · [Scored responses](answer_review.jsonl) · [Model call logs](runs/)","",
             "| Model | Budget | First draft | Full reads only | Selective reread | Split | Split alone correct¹ | Selective reread alone correct¹ | Paired p | Adjusted p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,g in groups.items():
        m,b = key
        stats = [sum(r[k] for r in g) for k in ("draft","full_only","single","split")]
        w,l = matched(g,"single")
        adj = f"{adjusted[key]:.3f}" if key in adjusted else "control"
        lines.append(f"| {names[m]} | {b:,} | "+" | ".join(map(str,stats+[w,l]))+f" | {pvals[key]:.3f} | {adj} |")
    lines += ["","¹ The paired counts compare split readers with selective rereading. Their sum is the number of questions where the two policies differed in correctness. The six tight-budget conditions share cases, and identical calls are reused across caps. The 26,000-token row is a control, excluded from the multiplicity adjustment.","",
              "## Coverage and usage","",
              "| Model | Budget | Mean docs reread of 20 | Full rereads | Both supporting docs reread | Mean tokens, single / split | Strict exact, single / split | Answer token F1, single / split |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (m,b),g in groups.items():
        lines.append(f"| {names[m]} | {b:,} | {mean(r['documents'] for r in g):.1f} | "
                     f"{sum(r['full'] for r in g)}/30 | {sum(r['both'] for r in g)}/30 | "
                     f"{mean(r['single_tokens'] for r in g):,.0f} / {mean(r['split_tokens'] for r in g):,.0f} | "
                     f"{sum(r['single_em'] for r in g)} / {sum(r['split_em'] for r in g)} | "
                     f"{mean(r['single_f1'] for r in g):.3f} / {mean(r['split_f1'] for r in g):.3f} |")
    reasons = Counter(c["stop_reason"] for c in calls)
    skipped = sum(not t["generation"] for r in records for s in r["scenarios"]
                  for side in ("single_calls","split_calls") for t in s[side])
    cost = sum(c["cost_usd"] for c in calls)
    wins = sum(sum(r["split"] for r in group) > sum(r["single"] for r in group)
               for (model, cap), group in groups.items() if cap < max(BUDGETS))
    lines[2:2] = [f"With three caps too small for a second full read, splitting scored higher than selective rereading in **{wins} of six** model–budget comparisons. The same split calls fit under every cap. The scores that change across budgets are the single agent’s revisions.", ""]
    lines += ["", "## Run checks","",
              f"All {len(rows)} model–question–budget combinations completed. There were {len(calls)} unique model calls. {reasons['stop']} stopped normally, {reasons['length_limit']} reached their generation limit, and {skipped} staged prompts were skipped for insufficient input allowance. The actual OpenRouter charges totaled ${cost:.4f}. Every call’s prompt matched its provider-reported input count. The scorer verified the maximum generation length from the remaining budget and charged shared calls to every scenario that used them.",""]
    (a.dir/"RESULTS.md").write_text("\n".join(lines))
    with (a.dir/"answer_review.jsonl").open("w") as f:
        for row in audit:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
