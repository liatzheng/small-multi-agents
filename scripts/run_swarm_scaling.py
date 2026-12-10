"""Paired 2/4/8/16-worker Qwen and Gemma runs with resumable JSONL logs."""
import argparse
import concurrent.futures as cf
import fcntl
import hashlib
import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import run_swarm as ref
from swarm_tokenizers import asset, load_template

HERE = Path(__file__).resolve().parents[1]
CORPUS = HERE / "results/swarm/problems.jsonl"
CORPUS_HASH = "c96c66780735816cb009ea70db20d4e150a4893b6cb109b6f408836d6273cfe7"
RUN_NAME = "qwen-gemma-2-4-8-16"
OUT = Path(os.environ.get("SWARM_RUNS_DIR", HERE / "runs")) / RUN_NAME
INFLIGHT = 64
LIMIT = 200_000
ROUTES = {"qwen": ("qwen/qwen3-14b", "deepinfra/fp8/priority"),
          "gemma": ("google/gemma-3-12b-it", "deepinfra/bf16/priority")}
SAMPLING = {**ref.SAMPLING[False], "frequency_penalty": 0, "presence_penalty": 0,
            "repetition_penalty": 1}
RETRY = dict(attempts=8, exponential_backoff_cap_s=60, socket_timeout_s=600,
             stream_deadline_s=900, http_codes=[408, 425, 429], all_5xx=True)
CELLS = tuple((model, workers) for workers in (2, 4, 8, 16) for model in ROUTES)
BASE_ORDER = (0, 1, 7, 2, 6, 3, 5, 4)
ORDERS = tuple(tuple((cell + shift) % len(CELLS) for cell in BASE_ORDER)
               for shift in range(len(CELLS)))


def retryable(status):
    return status in RETRY["http_codes"] or 500 <= status < 600


def source_hashes():
    names = ("run_swarm_scaling.py", "run_swarm.py", "run_ledger.py", "run_wide.py",
             "generate_ledger.py", "swarm_tokenizers.py")
    return {f"scripts/{name}": hashlib.sha256((HERE / "scripts" / name).read_bytes()).hexdigest()
            for name in names}


def load_corpus():
    problems = ref.read_problems(CORPUS)
    if hashlib.sha256(CORPUS.read_bytes()).hexdigest() != CORPUS_HASH or len({ref.problem_id(p) for p in problems}) != 100:
        raise ValueError("Unexpected 100-question corpus")
    return problems


def swarm_settings():
    manifest = OUT / "manifest.json"
    if not manifest.exists():
        raise SystemExit(f"Run scripts/run_swarm_scaling.py first; missing {manifest}")
    settings = json.loads(manifest.read_text())["settings"]
    if settings["sources"] != source_hashes() or settings["corpus_sha256"] != CORPUS_HASH:
        raise ValueError("The swarm results were recorded with a different harness or corpus")
    return settings


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY before running live trials")
    return key


def fetch_endpoint(key):
    model, tag = ROUTES[key]
    with urllib.request.urlopen(f"https://openrouter.ai/api/v1/models/{model}/endpoints", timeout=60) as r:
        endpoint, = [e for e in json.load(r)["data"]["endpoints"] if e["tag"] == tag]
    required = set(SAMPLING) | {"max_tokens", "seed"}
    if key == "qwen":
        required.add("reasoning")
    if not required.issubset(endpoint["supported_parameters"]):
        raise ValueError(f"{tag} missing {required.difference(endpoint['supported_parameters'])}")
    return endpoint


class MatchedChat(ref.QwenChat):
    expected_provider = "deepinfra"

    def __init__(self, key, auth, context, max_output):
        model, provider = ROUTES[key]
        self.setup(model, provider, auth, context, max_output,
                   False if key == "qwen" else None, "qwen" if key == "qwen" else "gemma3")

    def setup(self, model, provider, auth, context, max_output, thinking, family):
        ref.OpenRouterChat.__init__(self, model, provider, auth, asset(family, "tokenizer.json"), INFLIGHT)
        self.context, self.max_output = context, max_output
        self.thinking, self.stream = thinking, True
        self.details = threading.local()
        self.template = None if family == "qwen" else load_template(family)

    def count(self, messages):
        if self.template is None:
            return super().count(messages)
        text = self.template.render(messages=messages, bos_token="<bos>", eos_token="<eos>",
                                    enable_thinking=self.thinking is True, add_generation_prompt=True)
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def call(self, request):
        self.details.trace = {}
        reply = super().call(request)
        return {**reply, **self.details.trace}

    def post_stream(self, body):
        payload = json.dumps({**body, **SAMPLING, "stream": True}).encode()
        req = urllib.request.Request(ref.API_URL, payload, {"Authorization": f"Bearer {self.key}",
                                                           "Content-Type": "application/json"})
        failed = []
        for attempt in range(RETRY["attempts"]):
            since = time.monotonic()
            wait = min(RETRY["exponential_backoff_cap_s"], 2 ** attempt)
            try:
                data, _ = ref.read_stream(req, deadline_seconds=RETRY["stream_deadline_s"])
                error = data.get("error") or {}
                reason = data["choices"][0]["finish_reason"]
                if reason in (None, "error") or error:
                    code = int(error.get("code") or 0)
                    if code and not retryable(code):
                        raise RuntimeError(f"Stream failed with code {code}: {error.get('message')}")
                    raise ValueError(f"Incomplete stream or stream error {code}")
            except urllib.error.HTTPError as exc:
                with exc:
                    if not retryable(exc.code):
                        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {exc.read(400)!r}") from exc
                    issue = f"HTTP {exc.code}"
                    delay = exc.headers.get("Retry-After", "")
                    if delay.isdigit():
                        wait = max(wait, int(delay))
            except (OSError, ValueError, http.client.HTTPException) as exc:
                issue = repr(exc)[:200]
            else:
                if (data.get("provider") or "").lower() != self.expected_provider or data["reasoning_chars"]:
                    raise RuntimeError("Unexpected provider or reasoning content in response")
                self.details.trace = {"failed_attempts": failed, "cost_usd": data["usage"].get("cost"),
                                      "served_model": data.get("served_model")}
                return data, data["http_stream_seconds"], data["http_first_token_seconds"], attempt
            failed.append(dict(error=issue, seconds=round(time.monotonic()-since, 4), wait_s=wait))
            print(f"{self.model} attempt {attempt+1}: {issue}", flush=True)
            if attempt+1 < RETRY["attempts"]:
                time.sleep(wait)
        raise RuntimeError(f"Exhausted {len(failed)} attempts on {self.model}: {failed}")


def collect(key, chat, problems, n, seed, block):
    base = 42 + ref.SEED_STRIDE * seed
    settings = dict(protocol="matched-deepinfra-priority-2-4-8-16-v1", config=key, model=chat.model,
                    provider=chat.provider, N=n, seed=seed, sampling_base=base, sampling=SAMPLING,
                    retry_policy=RETRY, inflight=INFLIGHT, context=chat.context, max_output=chat.max_output,
                    safety_limit=LIMIT, timer="http_stream_seconds", corpus_sha256=CORPUS_HASH)
    path = OUT / key / f"n{n}/seed{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = ref.resume_log(path, settings, True, key=ref.problem_id)
    pending = [p for p in problems if ref.problem_id(p) not in done]
    if not pending:
        return

    def solve(p):
        row = ref.run_limited(ref.tree_steps(p, ref.UNCAPPED, base, n), chat, p, LIMIT)
        if any(c["reasoning_tokens"] for c in row["calls"]):
            raise ValueError("Unexpected reasoning tokens")
        return {**row, **settings, "problem_id": ref.problem_id(p), "block": block}

    print(f"START {key} N={n} seed={seed} block={block} remaining={len(pending)}", flush=True)
    with cf.ThreadPoolExecutor(INFLIGHT // n) as pool, path.open("a", encoding="utf-8") as stream:
        futures = [pool.submit(solve, p) for p in pending]
        fatal = None
        for future in cf.as_completed(futures):
            if future.cancelled():
                continue
            try:
                row = future.result()
            except Exception as exc:
                if fatal is None:
                    fatal = exc
                    for queued in futures:
                        queued.cancel()
                continue
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            stream.flush()
            print(f"SAVED {key} {n} {seed} {row['problem_id']} {row['status']} {row['wall_seconds']}s", flush=True)
        if fatal is not None:
            raise fatal


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.pilot:
        OUT = OUT.with_name(OUT.name + '-pilot')
    problems = load_corpus()
    auth = api_key()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        endpoints = {k: fetch_endpoint(k) for k in ROUTES}
        context = min(e["context_length"] for e in endpoints.values())
        max_output = min(e.get("max_completion_tokens") or e["context_length"] for e in endpoints.values())
        manifest = OUT / "manifest.json"
        settings = json.loads(json.dumps(dict(
            routes=ROUTES, context=context, max_output=max_output, corpus_sha256=CORPUS_HASH,
            sampling=SAMPLING, retry=RETRY, conditions=CELLS, order=ORDERS, inflight=INFLIGHT,
            safety_limit=LIMIT, pilot=args.pilot,
            sources=source_hashes())))
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous["settings"] != settings:
                raise ValueError("Harness or endpoint limits changed since first trial")
        else:
            manifest.write_text(json.dumps(dict(
                started_utc=datetime.now(timezone.utc).isoformat(),
                endpoints=endpoints, settings=settings), indent=2) + "\n")
        chats = {k: MatchedChat(k, auth, context, max_output) for k in ROUTES}
        try:
            blocks = 1 if args.pilot else 8
            seeds = 1 if args.pilot else 3
            for block in range(blocks):
                questions = problems[:1] if args.pilot else problems[block::blocks]
                for seed in range(seeds):
                    for cell in ORDERS[(block + seed) % len(ORDERS)]:
                        key, n = CELLS[cell]
                        collect(key, chats[key], questions, n, seed, block)
        finally:
            for chat in chats.values():
                chat.pool.shutdown()
                chat.fetchers.shutdown()
        print("COMPLETE: all trial slots collected", flush=True)


if __name__ == "__main__":
    main()
