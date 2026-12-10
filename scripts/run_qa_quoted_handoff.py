"""Run or replay the first-reader handoff intervention on the frozen replication cohort."""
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
from run_qa_budget import Team
from run_qa_handoff import HandoffChat, ROOT, digest
from run_qa_replication import DEST as BASELINE, LIMITS_TO_TEST, MODELS, SEEDS, Meter, save
from run_qa_window import TOTAL, WINDOW
from run_wide import SAMPLING, run_problem

DEST = ROOT / "results" / "qa_quoted_handoff"
HANDOFF = (
    "You are the first reader. Use your ten passages to prepare a handoff for the next reader. "
    "Follow the leader's plan for finding the intermediate clue. Send four labeled lines:\n"
    "Clue: Identify the relevant entity or fact and how it connects to the question. "
    "Include a final-answer fact only if your quoted passage directly supports it.\n"
    "Quote: Copy a short, exact quotation from your passages supporting the clue.\n"
    "Passage ID: Give the ID of the quoted passage.\n"
    "Open question: Ask the next reader what remains to be looked up, or ask them to verify "
    "a directly supported answer. If you cannot establish the clue, say what remains unknown "
    "in your batch. Never speak for the next reader or guess what their passages contain."
)


class QuotedHandoffTeam(Team):
    def generate(self, requests):
        if len(requests) == 2:
            groups = self.case["layouts"]["split"]
            first = next(i for i, group in enumerate(groups) if self.case["support"][0] in group)
            requests = list(requests)
            request = requests[first]
            _, user_message = request["messages"]
            requests[first] = {**request, "messages": [{"role": "system", "content": HANDOFF}, user_message]}
        return super().generate(requests)


def run_pair(case, baseline_path, chat, output, settings, replay):
    base = json.loads(baseline_path.read_text())
    stamp = {**settings, "baseline_run": digest(baseline_path)}
    partial = output.with_suffix(".partial")
    existing = output if output.exists() else partial
    if existing.exists():
        saved = json.loads(existing.read_text())
        if saved["settings"] != stamp:
            raise ValueError(f"Settings mismatch in {existing}")
        if existing == output and not replay:
            return
        cache = saved["calls"]
    else:
        if replay:
            raise FileNotFoundError(output)
        cache = {}

    prior_plans = {s["trace"][0]["signature"] for s in base["scenarios"] if s["method"] == "split"}
    assert len(prior_plans) == 1
    for sig in prior_plans:
        cache[sig] = base["calls"][sig]

    def checkpoint():
        save(partial, dict(settings=stamp, calls=cache))

    seed = base["seed"]
    limits = list(LIMITS_TO_TEST)
    random.Random(f"{case['id']}|{base['model']}|{seed}").shuffle(limits)
    scenarios = []
    for limit in limits:
        meter = Meter(chat, limit, cache, checkpoint, replay=replay)
        run_problem(steps(case, "planned_split", TOTAL, seed), QuotedHandoffTeam(case, meter))
        assert meter.trace[0]["signature"] in prior_plans
        scenarios.append(dict(limit=limit, method="quoted", tokens=meter.spent, trace=meter.trace))
    result = dict(id=case["id"], model=base["model"], seed=seed, settings=stamp, calls=cache,
                  reused_plans=sorted(prior_plans), scenarios=scenarios)
    if replay:
        assert result == saved
    else:
        save(output, result)
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--gemma-tokenizer", type=Path, required=True)
    parser.add_argument("--qwen-tokenizer", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    assert args.jobs > 0
    paths = [args.gemma_tokenizer, args.qwen_tokenizer]
    corpus = args.baseline / "cases.jsonl.gz"
    cases = {c["id"]: c for c in map(json.loads, gzip.open(corpus, "rt"))}
    original = json.loads(next((args.baseline/"runs").glob("*.json")).read_text())["settings"]
    assert len(cases) == 60 and original["corpus"] == digest(corpus)
    assert original["tokenizers"] == [digest(p) for p in paths]
    assert original["code"] == digest(ROOT/"run_qa_replication.py")
    assert all(digest(ROOT/f) == h for f,h in original["deps"].items())
    assert (original["seeds"], original["note_limits"]) == (list(SEEDS), list(LIMITS_TO_TEST))
    assert (original["window"], original["budget"], original["sampling"]) == (WINDOW,TOTAL,SAMPLING)
    settings = {**original, "intervention_code": digest(Path(__file__)), "handoff": HANDOFF}
    runs = args.out/"runs"
    runs.mkdir(exist_ok=True, parents=True)
    lock = os.open(runs, os.O_RDONLY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = []
    for case in cases.values():
        for model in MODELS:
            for seed in SEEDS:
                name = f"{model.split('/')[1]}--{seed}--{case['id']}.json"
                base = args.baseline/"runs"/name
                assert base.is_file()
                jobs.append((case, model, base, runs/name))
    random.Random(79307).shuffle(jobs)
    key = ""
    if not args.replay and any(not path.exists() for _, _, _, path in jobs):
        key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    clients = {model: HandoffChat(model, key, path, args.jobs) for model,path in zip(MODELS,paths)}
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            pending = {pool.submit(run_pair, c, b, clients[m], o, settings, args.replay): o
                       for c,m,b,o in jobs}
            failed = []
            for i, future in enumerate(as_completed(pending),1):
                try:
                    future.result()
                except Exception as exc:
                    failed.append(pending[future].name)
                    print(f"{pending[future].name}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    if i <= args.jobs and len(failed) == i and i >= 3:
                        for item in pending:
                            item.cancel()
                        raise RuntimeError("Initial requests failed; inspect before retrying.") from exc
                if i % 20 == 0:
                    print(f"{i}/{len(jobs)} model-question-seed pairs processed", flush=True)
            if failed:
                raise RuntimeError(f"{len(failed)} pairs require retry")
    finally:
        for chat in clients.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()
        os.close(lock)


if __name__ == "__main__":
    main()
