"""Evaluate the second reader as the team's final answerer on the frozen fresh cohort."""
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
from run_qa_window import TOTAL, WINDOW, document_request
from run_wide import SAMPLING

DEST = ROOT / "results" / "qa_direct_reader_holdout"
METHOD = "direct_reader"
SYSTEM = ("You are the second reader. Use the first reader's notes and your supplied passages "
          "to answer the question yourself. " + ANSWER)


def direct_request(case, group, plan, notes, seed):
    prefix = (f"Reading plan: {plan}\n\nFirst reader's notes:\n{notes}\n\n"
              "Your supplied passages:\n")
    return document_request(case, group, system=SYSTEM, prefix=prefix, seed=seed+3)


def run_pair(case, chat, seed, prior_path, output, protocol, mode):
    prior = json.loads(prior_path.read_text())
    assert (prior["id"], prior["model"], prior["seed"]) == (case["id"], chat.model, seed)
    base = STUDY / "baseline" / "runs" / prior_path.name
    assert prior["settings"]["baseline_run"] == digest(base)
    assert prior["settings"]["baseline_settings"] == protocol["baseline_settings"]
    assert prior["settings"]["intervention_code"] == protocol["saved_notes_code"]
    settings = dict(**protocol, prior_run=digest(prior_path))
    partial = output.with_suffix(".partial")
    cache = {}
    saved = None
    if mode != "check":
        existing = output if output.exists() else partial
        if mode == "replay" and not output.exists():
            raise FileNotFoundError(output)
        if existing.exists():
            saved = json.loads(existing.read_text())
            if saved["settings"] != settings:
                raise ValueError(f"Changed protocol or inputs at {existing}")
            cache = saved["calls"]
    def checkpoint():
        save(partial, dict(settings=settings, calls=cache))

    groups = case["layouts"]["split"]
    first = next(i for i, group in enumerate(groups) if case["support"][0] in group)
    assert len(groups[first]) == len(groups[1-first]) == 10 and case["support"][1] in groups[1-first]
    assert sorted(s["limit"] for s in prior["scenarios"]) == sorted(LIMITS_TO_TEST)
    stats = Counter()
    scenarios = []
    for previous in prior["scenarios"]:
        limit = previous["limit"]
        upstream = previous["trace"][:2]
        assert previous["method"] == "saved_notes"
        assert [e["stage"] for e in upstream] == ["plan", f"reader_{first}"]
        plan, note = [prior["calls"][e["signature"]] for e in upstream]
        spent = plan["total_tokens"] + note["total_tokens"]
        req = direct_request(case, groups[1-first], plan["final_text"], note["final_text"], seed)
        inp = chat.count(req["messages"])
        allowance = min(128, WINDOW-inp, TOTAL-spent-inp)
        stats.update(dict(settings=1, skipped=int(allowance <= 0), reduced=int(allowance < 128)))
        if mode == "check":
            continue
        meter = Meter(chat, limit, cache, checkpoint, replay=mode=="replay" or output.exists())
        meter.spent = spent
        meter.call(req)
        assert (meter.trace[0]["signature"] is None) == (allowance <= 0)
        scenarios.append(dict(method=METHOD, limit=limit, trace=upstream+meter.trace,
                              tokens=meter.spent, upstream_tokens=spent, answer_prompt_tokens=inp))
    if mode != "check":
        result = dict(id=case["id"], model=chat.model, seed=seed, settings=settings,
                      scenarios=scenarios, calls=cache)
        if output.exists():
            assert saved == result
        else:
            save(output, result)
            partial.unlink(missing_ok=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-tokenizer", type=Path, required=True)
    parser.add_argument("--qwen-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--jobs", type=int, default=12)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    mode = "check" if args.check else "replay" if args.replay else "live"
    corpus = STUDY / "baseline" / "cases.jsonl.gz"
    cases = list(map(json.loads, gzip.open(corpus, "rt")))
    settings = json.loads(next((PRIOR/"runs").glob("*.json")).read_text())["settings"]["baseline_settings"]
    paths = [args.gemma_tokenizer, args.qwen_tokenizer]
    assert len({c["id"] for c in cases}) == len(cases) == 60
    assert digest(corpus) == settings["corpus"] and [digest(p) for p in paths] == settings["tokenizers"]
    assert (settings["window"], settings["budget"], settings["sampling"]) == (WINDOW, TOTAL, SAMPLING)
    assert (settings["seeds"], settings["note_limits"]) == (list(SEEDS), list(LIMITS_TO_TEST))
    assert settings["code"] == digest(ROOT/"run_qa_replication.py")
    assert all(digest(ROOT/p) == h for p, h in settings["deps"].items())
    protocol = dict(baseline_settings=settings, saved_notes_code=digest(ROOT/"run_qa_saved_notes.py"),
                    code=digest(Path(__file__)))
    runs = args.out/"runs"
    jobs = []
    for c in cases:
        for m in MODELS:
            for z in SEEDS:
                name = f"{m.split('/')[1]}--{z}--{c['id']}.json"
                jobs.append((c,m,z,PRIOR/"runs"/name,runs/name))
    random.Random(79307).shuffle(jobs)
    if mode == "live":
        runs.mkdir(parents=True,exist_ok=True)
    lock = None
    if mode != "check":
        lock = os.open(runs,os.O_RDONLY)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    credential = ""
    if mode == "live" and any(not o.exists() for _,_,_,_,o in jobs):
        credential = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    chats = {m:HandoffChat(m,credential,p,args.jobs) for m,p in zip(MODELS,paths)}
    try:
        stats, failures = Counter(), []
        with ThreadPoolExecutor(args.jobs) as pool:
            pending = {pool.submit(run_pair,c,chats[m],z,p,o,protocol,mode):o for c,m,z,p,o in jobs}
            for i, future in enumerate(as_completed(pending),1):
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
                    print(f"{i}/{len(jobs)} pairs, {len(failures)} errors",flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} pairs require retry")
        print(dict(stats))
    finally:
        for chat in chats.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()
        if lock is not None:
            os.close(lock)


if __name__ == "__main__":
    main()
