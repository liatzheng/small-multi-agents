"""Paired 4/8-worker Qwen and Gemma rerun. Completed trials are flushed to resumable JSONL."""
import argparse
import sys
import concurrent.futures as cf
import fcntl
import hashlib
import http.client
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

SOURCE = Path.home() / ".codex/worktrees/gemma-swarm-reproduction/small-multi-agents"
sys.path.insert(0, str(SOURCE))

import run_swarm as ref
from compare_swarm_questions import CORPUS
from run_gemma_swarm import GemmaChat, invalid_template
from run_qwen_paired import CORPUS_HASH, INFLIGHT, LIMIT

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results/qwen-gemma-2-4-8-16"
GEMMA_ASSETS = Path.home() / "Library/Application Support/cs2823-gemma-swarm/tokenizers/gemma3"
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
    def __init__(self, key, auth, context, max_output):
        model, provider = ROUTES[key]
        tokenizer = ref.tokenizer_file() if key == "qwen" else GEMMA_ASSETS / "tokenizer.json"
        ref.OpenRouterChat.__init__(self, model, provider, auth, tokenizer, INFLIGHT)
        self.context, self.max_output = context, max_output
        self.thinking = False if key == "qwen" else None
        self.stream = True
        self.details = threading.local()
        if key == "gemma":
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols"])
            env.globals["raise_exception"] = invalid_template
            self.template = env.from_string((GEMMA_ASSETS / "chat_template.jinja").read_text())

    def count(self, messages):
        if self.thinking is None:
            return GemmaChat.count(self, messages)
        return super().count(messages)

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
                if (data.get("provider") or "").lower() != "deepinfra" or data["reasoning_chars"]:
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
    problems = ref.read_problems(CORPUS)
    if hashlib.sha256(CORPUS.read_bytes()).hexdigest() != CORPUS_HASH or len({ref.problem_id(p) for p in problems}) != 100:
        raise ValueError("Unexpected 100-question corpus")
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
            sources={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in [Path(__file__), *(SOURCE / name for name in (
                         "run_swarm.py", "run_gemma_swarm.py", "run_qwen_paired.py",
                         "compare_swarm_questions.py"))]})))
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous["settings"] != settings:
                raise ValueError("Harness or endpoint limits changed since first trial")
        else:
            manifest.write_text(json.dumps(dict(
                started_utc=datetime.now(timezone.utc).isoformat(),
                endpoints=endpoints, settings=settings), indent=2) + "\n")
        auth = os.getenv("OPENROUTER_API_KEY") or subprocess.check_output(
            ["/usr/bin/security", "find-generic-password", "-s", "OpenRouter", "-w"], text=True).strip()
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
