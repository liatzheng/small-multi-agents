"""Compare the existing handoff experiment with one model rereading the entire case."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import json
import os
from pathlib import Path

from run_qa import steps
from run_qa_handoff import BUDGET, GEMMA, QWEN, PROVIDERS, PILOT, ROOT, SEED, QWEN_TOKENIZER_SHA, HandoffChat, digest
from run_wide import SAMPLING, resume_log, run_problem


class SecondReading:
    def __init__(self, chat, draft):
        self.chat = chat
        self.draft = draft

    def generate(self, requests):
        request, = requests
        system, original = request["messages"]
        review = (f"Your answer from your first reading:\n{self.draft['final_text']}\n\n"
                  "Reread the passages and check your answer against the evidence. "
                  "Keep or revise your answer as warranted.\n\n" + original["content"])
        return self.chat.generate([{**request, "messages": [system, {**original, "content": review}],
                                    "cap": BUDGET - self.draft["total_tokens"]}])


def evaluate(case, model, client, baseline):
    if model == GEMMA:
        first = baseline[case["id"]]
    else:
        first = run_problem(steps(case, "single", BUDGET, SEED), client)
    draft, = first["calls"]
    final = run_problem(steps(case, "single", BUDGET, SEED), SecondReading(client, draft))
    total = first["total_tokens"] + final["total_tokens"]
    if total > BUDGET:
        raise ValueError("Combined readings exceeded the cap")
    return {"id": case["id"], "dataset": case["dataset"], "model": model, "provider": PROVIDERS[model],
            "budget": BUDGET, "seed": SEED, "sampling": SAMPLING, "reused_first_pass": model == GEMMA,
            "reasoning_enabled": False if model == QWEN else None, "first": first, "second": final,
            "total_tokens": total,
            "critical_output_tokens": first["critical_output_tokens"] + final["critical_output_tokens"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gemma-tokenizer", type=Path, required=True)
    p.add_argument("--qwen-tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, default=PILOT/"reread.jsonl")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.jobs < 1 or digest(args.qwen_tokenizer) != QWEN_TOKENIZER_SHA:
        p.error("Expected positive jobs and the original Qwen3-14B tokenizer.")
    case_file, baseline_file = PILOT/"cases.jsonl", PILOT/"gemma12b.jsonl"
    cases = [r for r in map(json.loads, case_file.read_text().splitlines()) if r["dataset"] == "musique"]
    baseline = {r["id"]: r for r in map(json.loads, baseline_file.read_text().splitlines())
                if r["dataset"] == "musique" and r["condition"] == "single" and r["model"] == GEMMA}
    settings = dict(protocol_sha256=digest(Path(__file__)), cases_sha256=digest(case_file),
                    baseline_sha256=digest(baseline_file), scoring_sha256=digest(ROOT/"run_qa.py"),
                    chat_sha256=digest(ROOT/"run_qa_handoff.py"), transport_sha256=digest(ROOT/"run_wide.py"),
                    gemma_tokenizer_sha256=digest(args.gemma_tokenizer), qwen_tokenizer_sha256=QWEN_TOKENIZER_SHA)
    if (len(cases) != 30 or set(baseline) != {case["id"] for case in cases}
            or any((r["cases_sha256"], r["budget"], r["seed"], r["provider"], r["sampling"]) !=
                   (settings["cases_sha256"], BUDGET, SEED, PROVIDERS[GEMMA], SAMPLING)
                   for r in baseline.values())):
        p.error("Baseline settings or sample do not match")
    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("Credential input ready: ")
    clients = {m: HandoffChat(m, key, tokenizer, args.jobs) for m, tokenizer in
               [(GEMMA, args.gemma_tokenizer), (QWEN, args.qwen_tokenizer)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.with_suffix(args.output.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            done = resume_log(args.output, settings, args.resume, key=lambda r: (r["id"], r["model"]))
            todo = [(case, m) for case in cases for m in clients if (case["id"], m) not in done]
            with args.output.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.jobs) as pool:
                for start in range(0, len(todo), args.jobs):
                    batch = todo[start:start+args.jobs]
                    futures = [pool.submit(evaluate, case, m, clients[m], baseline) for case, m in batch]
                    errors = []
                    for future in as_completed(futures):
                        try:
                            row = future.result()
                        except Exception as exc:
                            errors.append(exc)
                            continue
                        out.write(json.dumps({**settings, **row}, ensure_ascii=False) + "\n")
                        out.flush()
                    if errors:
                        raise errors[0]
                    print(f"{len(done)+start+len(batch)}/60 completed", flush=True)
    finally:
        for chat in clients.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()


if __name__ == "__main__":
    main()
