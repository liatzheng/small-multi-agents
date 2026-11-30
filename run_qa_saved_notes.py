"""Use paired, previously generated single-agent notes in the unchanged split team."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import gzip
import json
import os
from pathlib import Path
import random

from run_qa import steps
from run_qa_handoff import HandoffChat, ROOT, SequentialReaders, digest
from run_qa_replication import LIMITS_TO_TEST, MODELS, SEEDS, Meter, save
from run_qa_window import NOTES, TOTAL, WINDOW, document_request
from run_wide import SAMPLING

STUDY = ROOT / "results" / "qa_handoff_holdout"
DEST = ROOT / "results" / "qa_saved_notes_holdout"


def cached_call(meter, request, signature):
    meter.replay = True
    reply = meter.call(request)
    assert signature and meter.trace[-1]["signature"] == signature
    return reply


def run_pair(case, basepath, output, chat, manifest, mode):
    base = json.loads(basepath.read_text())
    settings = {**manifest, "baseline_run": digest(basepath)}
    assert base["settings"] == manifest["baseline_settings"]
    model, seed = base["model"], base["seed"]
    assert (case["id"], model) == (base["id"], chat.model)
    partial = output.with_suffix(".partial")
    cache = {}
    if mode != "check":
        existing = output if output.exists() else partial
        if existing.exists():
            saved = json.loads(existing.read_text())
            if saved["settings"] != settings:
                raise ValueError(f"Cannot resume mismatched settings in {existing}")
            if output.exists() and mode == "live":
                return
            cache = saved["calls"]
        if mode == "replay" and not output.exists():
            raise FileNotFoundError(output)

    controls = {(s["method"], s["limit"]): s["trace"] for s in base["scenarios"]}
    groups = case["layouts"]["split"]
    first = next(i for i, group in enumerate(groups) if case["support"][0] in group)
    assert case["support"][1] in groups[1-first] and all(len(group)==10 for group in groups)
    limits = list(LIMITS_TO_TEST)
    random.Random(f"{case['id']}|{model}|{seed}").shuffle(limits)
    scenarios = []
    reused = set()

    def checkpoint():
        save(partial, dict(settings=settings, calls=cache))

    for limit in limits:
        plan_event = controls["split", limit][0]
        note_event = controls["sequential", limit][0]
        assert (plan_event["stage"],note_event["stage"]) == ("plan",f"reader_{first}")
        for event in (plan_event,note_event):
            sig = event["signature"]
            assert sig and base["calls"][sig]["final_text"]
            if sig in cache:
                assert cache[sig] == base["calls"][sig]
            cache[sig] = base["calls"][sig]
            reused.add(sig)
        meter = Meter(chat, limit, cache, checkpoint)
        flow = steps(case, "planned_split", TOTAL, seed)
        plan_request, = next(flow)
        plan = cached_call(meter, plan_request, plan_event["signature"])
        reader_requests = flow.send([plan])
        stage = note_event["stage"]
        note_request = document_request(case, groups[first], stage, NOTES, seed=seed+first+1)
        note = cached_call(meter, note_request, note_event["signature"])
        if mode == "check":
            continue
        meter.replay = mode == "replay"
        history = {"calls": [{**note,"stage":stage}]}
        reports = SequentialReaders(case, history, meter).generate(reader_requests)
        assert reports[first]["final_text"] == base["calls"][note_event["signature"]]["final_text"]
        final = meter.generate(flow.send(reports))
        try:
            flow.send(final)
        except StopIteration:
            pass
        else:
            raise AssertionError("Unexpected stage after the final answer")
        assert [e["stage"] for e in meter.trace] == ["plan",stage,f"reader_{1-first}","answer"]
        scenarios.append(dict(limit=limit, method="saved_notes", tokens=meter.spent, trace=meter.trace))
    if mode == "check":
        return
    result = dict(id=case["id"], model=model, seed=seed, settings=settings,
                  calls=cache, reused=sorted(reused), scenarios=scenarios)
    if mode == "replay":
        assert result == saved
    else:
        save(output, result)
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=STUDY/"baseline")
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--gemma-tokenizer", type=Path, required=True)
    parser.add_argument("--qwen-tokenizer", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=16)
    mode_arg = parser.add_mutually_exclusive_group()
    mode_arg.add_argument("--replay", action="store_true")
    mode_arg.add_argument("--check", action="store_true")
    args = parser.parse_args()
    mode = "replay" if args.replay else "check" if args.check else "live"
    assert args.jobs > 0
    corpus = args.baseline/"cases.jsonl.gz"
    cases = {c["id"]:c for c in map(json.loads,gzip.open(corpus,"rt"))}
    original = json.loads(next((args.baseline/"runs").glob("*.json")).read_text())["settings"]
    paths = [args.gemma_tokenizer,args.qwen_tokenizer]
    assert len(cases)==60 and original["corpus"]==digest(corpus)
    assert original["tokenizers"]==[digest(p) for p in paths]
    assert original["code"]==digest(ROOT/"run_qa_replication.py")
    assert all(digest(ROOT/name)==value for name,value in original["deps"].items())
    assert (original["seeds"],original["note_limits"],original["sampling"]) == (list(SEEDS),list(LIMITS_TO_TEST),SAMPLING)
    assert (original["window"],original["budget"]) == (WINDOW,TOTAL)
    manifest = dict(baseline_settings=original, intervention_code=digest(Path(__file__)))
    runs = args.out/"runs"
    jobs = []
    for case in cases.values():
        for model in MODELS:
            for seed in SEEDS:
                name = f"{model.split('/')[1]}--{seed}--{case['id']}.json"
                basepath = args.baseline/"runs"/name
                assert basepath.is_file()
                jobs.append((case,model,basepath,runs/name))
    random.Random(79307).shuffle(jobs)
    if mode != "check":
        if mode == "live":
            runs.mkdir(exist_ok=True,parents=True)
        lock = os.open(runs,os.O_RDONLY)
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    key = ""
    if mode=="live" and any(not out.exists() for _,_,_,out in jobs):
        key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    clients = {m:HandoffChat(m,key,p,args.jobs) for m,p in zip(MODELS,paths)}
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = {pool.submit(run_pair,c,b,o,clients[m],manifest,mode):o for c,m,b,o in jobs}
            errors = []
            for i,future in enumerate(as_completed(futures),1):
                try:
                    future.result()
                except Exception as exc:
                    errors.append(futures[future].name)
                    print(f"{errors[-1]}: {type(exc).__name__}: {str(exc)[:300]}",flush=True)
                    if len(errors)==i and i>=3:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError("First three pairs failed") from exc
                if i%20==0:
                    print(f"{i}/{len(jobs)} pairs processed ({len(errors)} errors)",flush=True)
            if errors:
                raise RuntimeError(f"{len(errors)} pairs require retry")
    finally:
        for chat in clients.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()
        if mode != "check":
            os.close(lock)


if __name__ == "__main__":
    main()
