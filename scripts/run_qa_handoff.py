"""Paired parallel and sequential self-planned teams on the 30-question MuSiQue cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import threading

from run_qa import passages, steps
from run_wide import OpenRouterChat, SAMPLING, resume_log, run_problem

ROOT = Path(__file__).parent
PILOT = ROOT / "results" / "qa_pilot"
GEMMA = "google/gemma-3-12b-it"
QWEN = "qwen/qwen3-14b"
PROVIDERS = {GEMMA: "deepinfra/bf16", QWEN: "deepinfra/fp8"}
QWEN_TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
BUDGET, SEED = 32000, 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HandoffChat(OpenRouterChat):
    def __init__(self, model, key, tokenizer, jobs):
        super().__init__(model, PROVIDERS[model], key, tokenizer, jobs * 2)
        self.receipt = threading.local()

    def count(self, messages):
        if self.model == GEMMA:
            return super().count(messages)
        # Qwen3's system/user chat template with enable_thinking=False.
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def post(self, body):
        if self.model == QWEN:
            body = {**body, "reasoning": {"enabled": False}}
        data, seconds = super().post(body)
        usage = data["usage"]
        reason_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        msg = data["choices"][0]["message"]
        if self.model == QWEN and (reason_tokens or (msg.get("reasoning") or "").strip()
                                   or msg.get("reasoning_details") or "<think>" in (msg.get("content") or "")):
            raise ValueError("Qwen returned reasoning despite the non-thinking setting")
        self.receipt.value = {"cost_usd": usage.get("cost"), "generation_id": data.get("id"),
                              "reasoning_tokens": reason_tokens}
        return data, seconds

    def call(self, request):
        self.receipt.value = {}
        result = super().call(request)
        if result["total_tokens"] > request["cap"]:
            raise ValueError("Provider usage exceeded the stage budget")
        return {**result, **self.receipt.value}


class SequentialReaders:
    """Replay the plan and source report, then generate the target report and final answer."""
    def __init__(self, case, parallel, chat):
        self.case, self.chat = case, chat
        self.prior = {c["stage"]: c for c in parallel["calls"]}
        groups = case["layouts"]["split"]
        source, target = case["support"]
        self.source = next(i for i, g in enumerate(groups) if source in g)
        if target not in groups[1-self.source]:
            raise ValueError("Expected the two supporting passages in separate shards")

    def generate(self, requests):
        stage = requests[0]["stage"]
        if stage == "plan":
            return [self.prior["plan"]]
        if stage == "answer":
            return self.chat.generate(requests)
        if [r["stage"] for r in requests] != ["reader_0", "reader_1"]:
            raise ValueError("Unexpected reader requests")
        target = 1 - self.source
        source_reply = self.prior[f"reader_{self.source}"]
        request = requests[target]
        system, user = request["messages"]
        shard = passages(self.case, self.case["layouts"]["split"][target])
        before, separator, after = user["content"].rpartition("\n\n" + shard)
        if not separator or after:
            raise ValueError("Unexpected target reader prompt")
        text = (f"{before}\n\nReport from the other reader:\n{source_reply['final_text']}"
                f"\n\nYour supplied passages:\n{shard}")
        target_reply, = self.chat.generate([{**request, "messages": [system, {**user, "content": text}]}])
        return [source_reply, target_reply] if self.source == 0 else [target_reply, source_reply]


def make_row(case, model, sequential, chat, parallel):
    if sequential:
        relay = SequentialReaders(case, parallel, chat)
        row = run_problem(steps(case, "planned_split", BUDGET, SEED), relay)
        # run_problem sees two reader outputs in one batch. The handoff actually serializes them.
        row["rounds"] = 4
        row["critical_output_tokens"] = sum(c["output_tokens"] for c in row["calls"])
        row["critical_seconds"] = round(sum(c["seconds"] for c in row["calls"]), 2)
        replayed = ["plan", f"reader_{relay.source}"]
    elif model == GEMMA:
        row = dict(parallel)
        replayed = [c["stage"] for c in row["calls"]]
    else:
        row = run_problem(steps(case, "planned_split", BUDGET, SEED), chat)
        replayed = []
    source = next(i for i,g in enumerate(case["layouts"]["split"]) if case["support"][0] in g)
    return {**row, "model": model, "provider": PROVIDERS[model], "sampling": SAMPLING,
            "seed": SEED, "budget": BUDGET, "reasoning_enabled": False if model == QWEN else None,
            "condition": "sequential" if sequential else "parallel", "source_reader": source,
            "reused_stages": replayed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=PILOT/"cases.jsonl")
    p.add_argument("--baseline", type=Path, default=PILOT/"gemma12b.jsonl")
    p.add_argument("--output", type=Path, default=PILOT/"handoff.jsonl")
    p.add_argument("--gemma-tokenizer", required=True, type=Path)
    p.add_argument("--qwen-tokenizer", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.jobs < 1 or not 1 <= args.limit <= 30:
        p.error("jobs must be positive and limit between 1 and 30")
    if digest(args.qwen_tokenizer) != QWEN_TOKENIZER_SHA:
        p.error("expected the Qwen3-14B tokenizer at revision 40c069824f4251a91eefaf281ebe4c544efd3e18")
    cohort = [c for c in map(json.loads, args.cases.read_text().splitlines()) if c["dataset"] == "musique"]
    cases_sha = digest(args.cases)
    old = {r["id"]:r for r in map(json.loads,args.baseline.read_text().splitlines())
           if r["dataset"]=="musique" and r["condition"]=="planned_split" and r["model"]==GEMMA}
    if (len(cohort) != 30 or set(old) != {c["id"] for c in cohort}
            or any((r["cases_sha256"],r["budget"],r["seed"],r["sampling"],r["provider"]) !=
                   (cases_sha,BUDGET,SEED,SAMPLING,PROVIDERS[GEMMA]) for r in old.values())):
        p.error("Gemma baseline does not match the expected cohort or run settings")
    cases = cohort[:args.limit]
    settings = dict(protocol_sha256=digest(Path(__file__)), scoring_sha256=digest(ROOT/"run_qa.py"),
                    transport_sha256=digest(ROOT/"run_wide.py"), cohort_sha256=cases_sha,
                    baseline_sha256=digest(args.baseline), gemma_tokenizer_sha256=digest(args.gemma_tokenizer),
                    qwen_tokenizer_sha256=QWEN_TOKENIZER_SHA)
    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("Credential input ready: ")
    clients = {m:HandoffChat(m, key, tok, args.jobs) for m,tok in
               [(GEMMA,args.gemma_tokenizer),(QWEN,args.qwen_tokenizer)]}
    key_fields = lambda r: (r["id"], r["model"], r["condition"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.with_suffix(args.output.suffix+".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            resume_log(args.output, settings, args.resume, key=key_fields)
            rows = {}
            if args.output.exists():
                for line in args.output.read_text().splitlines():
                    r = json.loads(line)
                    k = key_fields(r)
                    if k in rows:
                        raise ValueError(f"Duplicate result {k}")
                    rows[k] = r
            with args.output.open("a",encoding="utf-8") as dst, ThreadPoolExecutor(args.jobs) as pool:
                for cond in ("parallel","sequential"):
                    pending = [(c,m) for c in cases for m in clients if (c["id"],m,cond) not in rows]
                    for start in range(0,len(pending),args.jobs):
                        futures = []
                        for c,m in pending[start:start+args.jobs]:
                            base = rows.get((c["id"],m,"parallel")) if cond=="sequential" else old[c["id"]]
                            futures.append(pool.submit(make_row,c,m,cond=="sequential",clients[m],base))
                        errors = []
                        for f in as_completed(futures):
                            try:
                                r = f.result()
                            except Exception as exc:
                                errors.append(exc)
                                continue
                            r.update(settings)
                            rows[key_fields(r)] = r
                            dst.write(json.dumps(r,ensure_ascii=False)+"\n")
                            dst.flush()
                        print(f"{len(rows)} saved model–question–condition results",flush=True)
                        if errors:
                            raise errors[0]
    finally:
        for chat in clients.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()


if __name__=="__main__":
    main()
