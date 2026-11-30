"""Verify the hard context and token limits, and score each paired comparison offline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from run_qa import answer_score, normalize, parse
from run_qa_budget import DATA, LIMITS
from run_qa_handoff import GEMMA, QWEN, ROOT, digest
from run_qa_window import BUDGET_RUNS, DEST, TOTAL, WINDOW, read_cases
from run_qa_window_notes import NOTE_LIMIT
from score_qa_budget import prior_judgments
from score_qa_length import exact_p, extracted, holm, identity

METHODS = ("one_window", "sequential", "split")
NAMES = {GEMMA:"Gemma 3 12B", QWEN:"Qwen3-14B"}


def check_record(record, case):
    assert record["window"] == WINDOW and record["total_budget"] == TOTAL
    assert record["all_document_input"] > WINDOW
    first, second = record["source_ids"], record["target_ids"]
    assert len(first)==len(second)==10 and set(first).isdisjoint(second)
    assert set(first+second)==set(case["documents"])
    assert case["support"][0] in first and case["support"][1] in second
    selected = record["one_window_ids"]
    assert selected == [key for key in case["documents"] if key in set(selected)] and 0<len(selected)<20
    source_path = BUDGET_RUNS / (record["model"].split("/")[1]+"--"+case["id"]+".json")
    assert digest(source_path) == record["source_record_sha256"]
    prior = json.loads(source_path.read_text())
    assert set(record["calls"])==set(METHODS)
    for method,count in zip(METHODS,(1,2,4)):
        calls = record["calls"][method]
        assert len(calls)==count and calls[-1]["stage"]=="answer"
        used = 0
        for c in calls:
            size, out = c["input_tokens"], c["output_tokens"]
            assert size == c["local_input_tokens"] and c["provider"] == "DeepInfra"
            assert c["model"] == record["model"] and not c["reasoning_tokens"]
            assert c["budget"] == size+c["max_tokens"]
            assert c["max_tokens"] == min(LIMITS[c["stage"]],WINDOW-size,TOTAL-used-size)
            assert c["total_tokens"] == size+out <= WINDOW and 0<=out<=c["max_tokens"]
            if method == "split":
                source = prior["generations"][c["request_hash"]]
                assert all(c[k]==v for k,v in source.items())
            used += c["total_tokens"]
        assert used <= TOTAL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=DEST)
    p.add_argument("--out",type=Path,help="Output directory, defaults to --dir")
    p.add_argument("--pending",action="store_true")
    a = p.parse_args()
    out = a.out or a.dir
    cases = {c["id"]:c for c in read_cases()}
    previous = prior_judgments()
    for item in map(json.loads,(ROOT/"results"/"qa_budget"/"answer_review.jsonl").open()):
        key = identity(item["id"],item["answer"])
        ok = bool(item["equivalent"])
        assert key not in previous or previous[key]==ok
        previous[key] = ok
    path = a.dir/"review_decisions.json"
    decisions = json.loads(path.read_text()) if path.exists() else {}
    assert all(v in (0,1) for v in decisions.values())
    pending = defaultdict(dict)
    reviewed = []
    records = [json.loads(f.read_text()) for f in sorted((a.dir/"runs").glob("*.json"))]
    extensions = [json.loads(f.read_text()) for f in sorted((a.dir/"notes768").glob("*.json"))]
    for r in records+extensions:
        trial = "notes768" if "note_limit" in r else "primary"
        q = r["id"]
        case = cases[q]
        for method,calls in r["calls"].items():
            raw = calls[-1]["final_text"]
            prediction, _, _ = parse(raw)
            text = extracted(dict(prediction=prediction,calls=calls))
            tag = identity(q,text)
            em, f1 = answer_score(prediction,case["answers"])
            if not text:
                ok, reason = False,"empty"
            elif em or any(normalize(text)==normalize(ref) for ref in case["answers"]):
                ok, reason = True,"exact"
            elif tag in previous:
                ok, reason = previous[tag],"previous review"
            elif tag in decisions:
                ok, reason = bool(decisions[tag]),"masked review"
            else:
                pending[q][tag] = text
                continue
            reviewed.append(dict(id=q,model=r["model"],trial=trial,method=method,answer=text,equivalent=ok,
                                 assessment=reason,strict_em=em,token_f1=f1,
                                 tokens=sum(c["total_tokens"] for c in calls)))
    if a.pending:
        for q,v in sorted(pending.items()):
            print(json.dumps([cases[q]["question"],cases[q]["answers"],sorted(v.items())],ensure_ascii=False))
        return
    if pending:
        raise ValueError("Review the remaining masked answers using --pending")
    expected = {(q,m) for q in cases for m in NAMES}
    assert {(r["id"],r["model"]) for r in records}==expected and len(records)==60
    assert sum(r["trial"]=="primary" for r in reviewed)==180
    data_hash = digest(DATA)
    code_hash = digest(Path(__file__).with_name("run_qa_window.py"))
    for r in records:
        assert r["data_sha256"]==data_hash and r["code_sha256"]==code_hash
        check_record(r,cases[r["id"]])
    cells = {(m,k):{r["id"]:r for r in reviewed if r["trial"]=="primary" and r["model"]==m and r["method"]==k}
             for m in NAMES for k in METHODS}
    lines = ["# Reading with a 7,168-token context window", "",
             "All methods had 14,000 tokens per question across calls. Scores count reference-equivalent answers out of 30 matched MuSiQue questions per model. [Methods](README.md) · [Answers by question](answer_review.jsonl) · [Call receipts](runs/)", "",
             "| Model | Policy | Correct | Strict exact | Answer token F1 | Mean total tokens | Mean documents seen | Both supporting docs seen |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    labels = dict(one_window="Single, one window",sequential="Single, two windows",split="Split team")
    contrasts = {}
    for m,name in NAMES.items():
        subset = [r for r in records if r["model"]==m]
        for k in METHODS:
            rows = list(cells[m,k].values())
            ids = [r["one_window_ids"] if k=="one_window" else r["source_ids"]+r["target_ids"] for r in subset]
            both = sum(set(cases[r["id"]]["support"]).issubset(docs) for r,docs in zip(subset,ids))
            lines.append(f"| {name} | {labels[k]} | {sum(r['equivalent'] for r in rows)} | "
                         f"{sum(r['strict_em'] for r in rows)} | {mean(r['token_f1'] for r in rows):.3f} | "
                         f"{mean(r['tokens'] for r in rows):,.0f} | {mean(map(len,ids)):.1f} | {both}/30 |")
        team = cells[m,"split"]
        for k in ("one_window","sequential"):
            single = cells[m,k]
            wins = sum(team[q]["equivalent"] and not single[q]["equivalent"] for q in cases)
            losses = sum(single[q]["equivalent"] and not team[q]["equivalent"] for q in cases)
            contrasts[m,k] = (wins,losses)
    adjusted = holm({m:exact_p(*contrasts[m,"sequential"]) for m in NAMES})
    lines += ["","## Paired comparisons","","| Model | Single-agent comparator | Team alone correct | Single alone correct | Same outcome | Paired p | Holm-adjusted p |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (m,k),(w,l) in contrasts.items():
        adj = f"{adjusted[m]:.3f}" if k=="sequential" else "descriptive"
        lines.append(f"| {NAMES[m]} | {labels[k]} | {w} | {l} | {30-w-l} | {exact_p(w,l):.3f} | {adj} |")
    new = [c for r in records for k in ("one_window","sequential") for c in r["calls"][k]]
    reused = [c for r in records for c in r["calls"]["split"]]
    all_calls = new+reused
    assert len({c["generation_id"] for c in all_calls})==len(all_calls)==420
    stops = Counter(c["stop_reason"] for c in all_calls)
    size = [r["all_document_input"] for r in records]
    reader_max = max(c["budget"] for c in reused if c["stage"].startswith("reader"))
    lines += ["","## Run checks","",
              f"All 60 model–question pairs completed. A full 20-document prompt required {min(size):,}–{max(size):,} input tokens. The largest split-reader call reserved {reader_max:,} tokens including maximum output. The scorer verified both limits and metered usage on all 420 calls. {stops['stop']} stopped normally and {stops['length_limit']} reached their output limit. The 180 fresh calls cost ${sum(c['cost_usd'] for c in new):.4f}. The 240 exact team replays incurred no new charge and counted in full against the team’s token allowance.", ""]
    if extensions:
        more = [r for r in reviewed if r["trial"]=="notes768"]
        assert len(more)==60 and {r["id"] for r in extensions}==set(cases)
        extended = {k:{r["id"]:r for r in more if r["method"]==k} for k in ("sequential","split")}
        followup_calls = []
        extended_hash = digest(Path(__file__).with_name("run_qa_window_notes.py"))
        for r in extensions:
            assert r["model"]==GEMMA and r["window"]==WINDOW and r["total_budget"]==TOTAL
            assert r["note_limit"]==NOTE_LIMIT and r["code_sha256"]==extended_hash
            base_path = a.dir/"runs"/(GEMMA.split("/")[1]+"--"+r["id"]+".json")
            assert r["base_sha256"]==digest(base_path)
            base = json.loads(base_path.read_text())
            known = {c["request_hash"]:c for method in ("sequential","split") for c in base["calls"][method]}
            for k in ("sequential","split"):
                used = 0
                assert len(r["calls"][k])==len(base["calls"][k])
                for c in r["calls"][k]:
                    size = c["input_tokens"]
                    limit = NOTE_LIMIT if c["stage"].startswith("reader_") else LIMITS[c["stage"]]
                    assert c["max_tokens"]==min(limit,WINDOW-size,TOTAL-used-size)
                    assert size==c["local_input_tokens"] and c["model"]==GEMMA and c["provider"]=="DeepInfra"
                    assert c["total_tokens"]==size+c["output_tokens"]<=WINDOW
                    assert 0<=c["output_tokens"]<=c["max_tokens"]
                    assert c["replayed"]==(c["request_hash"] in known)
                    if c["replayed"]:
                        assert all(c[key]==v for key,v in known[c["request_hash"]].items())
                    used += c["total_tokens"]
                    followup_calls.append(c)
                assert used<=TOTAL
        w = sum(extended["split"][q]["equivalent"] and not extended["sequential"][q]["equivalent"] for q in cases)
        l = sum(extended["sequential"][q]["equivalent"] and not extended["split"][q]["equivalent"] for q in cases)
        lines += ["## Gemma follow-up with longer notes", "",
                  "In the primary run Gemma hit the 384-token self-note limit on 22/30 questions. All final answers finished normally. We repeated both Gemma policies with 768 tokens available for notes and reader reports. This comparison was added after inspecting the first run.", "",
                  "| Policy | Correct | Strict exact | Mean tokens | Notes or reports at their output limit |",
                  "|---|---:|---:|---:|---:|"]
        for k,cell in extended.items():
            cut = sum(c["stop_reason"]=="length_limit" for r in extensions for c in r["calls"][k] if c["stage"].startswith("reader"))
            lines.append(f"| {labels[k]} | {sum(r['equivalent'] for r in cell.values())} | {sum(r['strict_em'] for r in cell.values())} | {mean(r['tokens'] for r in cell.values()):,.0f} | {cut} |")
        fresh = [c for c in followup_calls if not c["replayed"]]
        assert len({c["generation_id"] for c in fresh+all_calls})==len(fresh)+len(all_calls)
        lines += ["",f"The team alone answered {w} correctly and the single agent alone answered {l} correctly (two-sided paired p = {exact_p(w,l):.3f}). The follow-up used {len(fresh)} fresh calls and {len(followup_calls)-len(fresh)} exact replays. Its additional charge was ${sum(c['cost_usd'] for c in fresh):.4f}. Both methods had the original 7,168-token window and 14,000-token total allowance. [Follow-up call logs](notes768/)",""]
        final_cuts = sum(c["stop_reason"]=="length_limit" for c in followup_calls if c["stage"]=="answer")
        lines += [f"{final_cuts} follow-up final answer reached its output limit. Changing an output allowance can change the sampled result even when a response stops early. With one sample per question, this follow-up cannot isolate the contribution of extra note space from sampling variation.", ""]
    out.mkdir(parents=True,exist_ok=True)
    (out/"RESULTS.md").write_text("\n".join(lines))
    with (out/"answer_review.jsonl").open("w") as f:
        for r in reviewed:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
