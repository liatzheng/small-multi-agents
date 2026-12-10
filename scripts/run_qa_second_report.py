"""Rerun the saved-notes team's final call using its second reader's report alone."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import gzip
import json
import os
from pathlib import Path
import random

from run_qa import ANSWER
from run_qa_handoff import HandoffChat, ROOT, digest
from run_qa_replication import LIMITS_TO_TEST, MODELS, SEEDS, Meter, save
from run_qa_saved_notes import DEST as PRIOR, STUDY
from run_qa_window import TOTAL, WINDOW, request
from run_wide import SAMPLING

DEST = ROOT / "results" / "qa_second_report_holdout"
METHOD = "second_report"


def final_request(question, seed, reports):
    # Preserve the original header, group numbers and order. Only remove the first read.
    body = "\n\n".join(f"Reader {idx+1}: {text}" for idx,text in sorted(reports.items()))
    return request("answer", ANSWER, f"Question: {question}\n\nReader reports:\n{body}", seed+3)


def run_pair(case, prior_path, out, chat, settings, mode):
    old = json.loads(prior_path.read_text())
    model, seed = old["model"], old["seed"]
    assert case["id"] == old["id"] and model == chat.model
    assert old["settings"]["baseline_settings"] == settings["baseline_settings"]
    assert old["settings"]["intervention_code"] == settings["saved_notes_code"]
    stamp = dict(**settings, prior_run=digest(prior_path))
    cache = {}
    partial = out.with_suffix(".partial")
    if mode != "check":
        existing = out if out.exists() else partial
        if mode == "replay" and not out.exists():
            raise FileNotFoundError(out)
        if existing.exists():
            saved = json.loads(existing.read_text())
            if saved["settings"] != stamp:
                raise ValueError(f"Mismatched inputs for {out.name}")
            if mode == "live" and out.exists():
                return Counter()
            cache = saved["calls"]

    def checkpoint():
        save(partial, dict(settings=stamp, calls=cache))

    scenarios, summary = [], Counter()
    first = next(i for i,g in enumerate(case["layouts"]["split"]) if case["support"][0] in g)
    assert case["support"][1] in case["layouts"]["split"][1-first]
    assert sorted(s["limit"] for s in old["scenarios"]) == sorted(LIMITS_TO_TEST)
    for previous in old["scenarios"]:
        assert previous["method"]=="saved_notes"
        trace = previous["trace"]
        assert [e["stage"] for e in trace]==["plan",f"reader_{first}",f"reader_{1-first}","answer"]
        reused = [old["calls"][e["signature"]] for e in trace[:3]]
        upstream_cost = sum(call["total_tokens"] for call in reused)
        reports = {first:reused[1]["final_text"], 1-first:reused[2]["final_text"]}
        limit = previous["limit"]
        # The exact original request, accounting and output allowance must replay first.
        control = Meter(chat,limit,old["calls"],None,replay=True)
        control.spent = upstream_cost
        control.call(final_request(case["question"],seed,reports))
        assert control.trace==trace[3:] and control.spent==previous["tokens"]
        req = final_request(case["question"],seed,{1-first:reports[1-first]})
        size = chat.count(req["messages"])
        skipped = size >= min(WINDOW,TOTAL-upstream_cost)
        old_skipped = trace[-1]["signature"] is None
        assert old_skipped or not skipped
        summary.update(dict(settings=1, old_skipped=int(old_skipped), new_skipped=int(skipped)))
        if mode=="check":
            continue
        meter = Meter(chat,limit,cache,checkpoint,replay=(mode=="replay"))
        meter.spent = upstream_cost
        meter.call(req)
        assert (meter.trace[0]["signature"] is None)==skipped
        scenarios.append(dict(method=METHOD, limit=limit, trace=trace[:3]+meter.trace,
                              tokens=meter.spent, upstream_tokens=upstream_cost, final_prompt_tokens=size))
    if mode!="check":
        result=dict(id=case["id"],model=model,seed=seed,settings=stamp,calls=cache,scenarios=scenarios)
        if mode=="replay":
            assert result==saved
        else:
            save(out,result)
            partial.unlink(missing_ok=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEST)
    parser.add_argument("--prior",type=Path,default=PRIOR)
    parser.add_argument("--gemma-tokenizer",type=Path,required=True)
    parser.add_argument("--qwen-tokenizer",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=16)
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    mode="check" if args.check else "replay" if args.replay else "live"
    if args.jobs<1:
        parser.error("jobs must be positive")
    corpus=STUDY/"baseline/cases.jsonl.gz"
    cases={c["id"]:c for c in map(json.loads,gzip.open(corpus,"rt"))}
    prior_runs=args.prior/"runs"
    settings=json.loads(next(prior_runs.glob("*.json")).read_text())["settings"]["baseline_settings"]
    paths=[args.gemma_tokenizer,args.qwen_tokenizer]
    assert len(cases)==60 and digest(corpus)==settings["corpus"]
    assert [digest(p) for p in paths]==settings["tokenizers"]
    assert (settings["window"],settings["budget"],settings["seeds"],settings["note_limits"],settings["sampling"])==(WINDOW,TOTAL,list(SEEDS),list(LIMITS_TO_TEST),SAMPLING)
    assert settings["code"]==digest(ROOT/"run_qa_replication.py")
    assert all(digest(ROOT/p)==v for p,v in settings["deps"].items())
    stamp=dict(baseline_settings=settings, saved_notes_code=digest(ROOT/"run_qa_saved_notes.py"),
               code=digest(Path(__file__)))
    runs=args.out/"runs"
    jobs=[]
    for case in cases.values():
        for model in MODELS:
            for seed in SEEDS:
                name=f"{model.split('/')[1]}--{seed}--{case['id']}.json"
                assert (prior_runs/name).is_file()
                jobs.append((case,model,prior_runs/name,runs/name))
    random.Random(79307).shuffle(jobs)
    if mode!="check":
        if mode=="live":
            runs.mkdir(parents=True,exist_ok=True)
        lock=os.open(runs,os.O_RDONLY)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    key=""
    if mode=="live" and any(not out.exists() for _,_,_,out in jobs):
        key=os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    chats={m:HandoffChat(m,key,path,args.jobs) for m,path in zip(MODELS,paths)}
    try:
        failures=[]
        stats=Counter()
        with ThreadPoolExecutor(args.jobs) as pool:
            pending={pool.submit(run_pair,c,p,o,chats[m],stamp,mode):o for c,m,p,o in jobs}
            for i,future in enumerate(as_completed(pending),1):
                try:
                    stats.update(future.result())
                except Exception as exc:
                    failures.append(pending[future].name)
                    print(f"{failures[-1]}: {type(exc).__name__}: {str(exc)[:250]}",flush=True)
                    if len(failures)==i and i>=3:
                        for f in pending:
                            f.cancel()
                        raise
                if i%40==0:
                    print(f"{i}/{len(jobs)} pairs processed ({len(failures)} errors)",flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} pairs to resume")
        print(dict(stats))
    finally:
        for chat in chats.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()
        if mode!="check":
            os.close(lock)


if __name__=="__main__":
    main()
