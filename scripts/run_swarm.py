"""Run the swarm-scaling grid: single agents over many seeds, and a tree swarm at N workers.

    python3 run_swarm.py PROBLEMS --out-dir results/swarm --system single \
        --model qwen/qwen3-32b --thinking on --seeds 16
    python3 run_swarm.py PROBLEMS --out-dir results/swarm --system tree \
        --model qwen/qwen3-14b --thinking off --workers 2 4 8 16 --seeds 3

No agent is told a budget and no call is capped below what the endpoint allows. The only
limit is a per-run safety limit on total tokens; a run that reaches it stops and is logged
with status safety_limit, as a failure. Logs go to OUT_DIR/<system>/<model>_<thinking>/
n<N>/seed<k>.jsonl, one line per problem, and --resume continues them.

Each run logs several times (TIME_MEASURES): the whole run's wall clock, critical paths
through the calls' dependency graph in seconds (with and without retries, and split into
time to the first token and decoding), and in tokens, with ideal_time as Ord defines it. The
same --inflight for every system keeps the provider's load equal. A latency calibration runs a
few problems one call at a time, such as --first-problems 20 --inflight 1 into its own out-dir.
"""

import argparse
import http.client
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_ledger import CUSTOMERS
from run_ledger import (FAN_IN, MERGEABLE_MERGE_PROMPT, MERGEABLE_PLAN_PROMPT, TRACE,
                        TRACE_ANSWER_PROMPT, TRACE_RECONSTRUCT_PROMPT, TRACE_WORK_PROMPT,
                        extract_report, finish, merge_reports, merge_steps, read_problems,
                        reconstruct_steps, reply_status, report_fields, single_steps,
                        team_messages, worker_steps)
from run_wide import API_URL, REQUEST_DEADLINE, RETRY_CODES, OpenRouterChat, resume_log

# All Qwen3 sizes share this tokenizer; pinned to the Qwen3-14B revision of 2026-11-30.
TOKENIZER_URL = ("https://huggingface.co/Qwen/Qwen3-14B/resolve/"
                 "40c069824f4251a91eefaf281ebe4c544efd3e18/tokenizer.json")
# From the Qwen3 model cards: thinking mode uses generation_config.json's values, and
# non-thinking mode (also the 2507 instruct models) the card's suggested ones.
SAMPLING = {True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0},
            False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0}}
UNCAPPED = 10 ** 9
# Room left in the context window for the chat template's tokens the local count may miss.
MARGIN = 256
# Sampling seeds of seed index k start at 42 + SEED_STRIDE * k; a tree run uses fewer than
# 64 consecutive seeds, so runs never share one.
SEED_STRIDE = 1000


def bundle_prompts(per):
    """The tree_mergeable prompts, with each worker holding per consecutive stores' ledgers.

    per = 1 leaves them exactly as tree_mergeable has them. Only the sentences saying what one
    worker sees change; nothing about how to work is added.
    """
    if per == 1:
        return MERGEABLE_PLAN_PROMPT, TRACE_WORK_PROMPT, TRACE_RECONSTRUCT_PROMPT, MERGEABLE_MERGE_PROMPT
    swaps = [
        (MERGEABLE_PLAN_PROMPT, "Each worker will receive one store's ledger and your instruction",
         f"Each worker will receive the ledgers of {per} stores and your instruction"),
        (TRACE_WORK_PROMPT, "You see one store's ledger and an instruction.",
         f"You see the ledgers of {per} stores and an instruction."),
        (TRACE_RECONSTRUCT_PROMPT, "followed the instruction below on one store's ledger",
         f"followed the instruction below on the ledgers of {per} stores"),
        (MERGEABLE_MERGE_PROMPT, "followed the instruction below on one store's ledger",
         f"followed the instruction below on the ledgers of {per} stores"),
    ]
    out = []
    for prompt, old, new in swaps:
        if prompt.count(old) != 1:
            raise ValueError(f"prompt changed; cannot find {old!r}")
        out.append(prompt.replace(old, new))
    return tuple(out)


# A merger that writes only its result, instead of every calculation.
NO_TRACE = "Do not write out your work; give only the result."
# The key-split merge: this many mergers, each combining every report for a fixed share of the
# generator's customer names. The routing by name is a designer choice, labelled as such.
KEY_MERGERS = 4
KEY_MERGE_RULE = (" You handle only some of the customers: combine the entries for the customers "
                  "named below, across every input, and leave out every other customer.")
KEY_RECONSTRUCT_RULE = " Each report below already combines every store for the customers it names."


def key_groups(k=KEY_MERGERS):
    names = sorted(CUSTOMERS)
    return [names[g * len(names) // k:(g + 1) * len(names) // k] for g in range(k)]


def tree_steps(problem, budget, seed, workers, merge="trace"):
    """A leader writes the instruction, workers each take width / workers consecutive stores,
    and agents merge their reports.

    merge "trace" is tree_mergeable's tree of mergers, each writing out its work; "notrace" is
    the same tree writing only results; "split" has KEY_MERGERS mergers in parallel, each
    combining every report for its share of customers, then one agent answering from those;
    "split_notrace" is "split" writing only results.
    """
    width = len(problem["stores"])
    if width % workers:
        raise ValueError(f"{width} stores do not split evenly over {workers} workers")
    per = width // workers
    plan_prompt, work_prompt, reconstruct_prompt, merge_prompt = bundle_prompts(per)
    if merge in ("notrace", "split_notrace"):
        reconstruct_prompt = reconstruct_prompt.replace(TRACE, NO_TRACE)
        merge_prompt = merge_prompt.replace(TRACE, NO_TRACE)
    messages = [{"role": "system", "content": plan_prompt},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{problem['stores'][0]}\n\n"
                                            f"Question: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget, "seed": seed, "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    instruction = reply["final_text"].strip() if reply["stop_reason"] == "stop" else ""
    if not instruction:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    bundled = {**problem, "stores": ["\n\n".join(problem["stores"][g * per:(g + 1) * per])
                                     for g in range(workers)]}
    reports = yield from worker_steps(bundled, instruction, budget, seed, calls, work_prompt)
    if merge in ("split", "split_notrace"):
        labelled = [(f"Stores {(i - 1) * per + 1}-{i * per}" if per > 1 else f"Store {i}", r)
                    for i, r in enumerate(reports, start=1)]
        groups = key_groups()
        requests = []
        for g, names in enumerate(groups):
            messages = team_messages(merge_prompt + KEY_MERGE_RULE, problem, instruction, labelled)
            messages[1]["content"] += f"\n\nYour customers: {', '.join(names)}."
            # Each key merger reads every report, so it waits for the whole worker round.
            requests.append({"messages": messages, "cap": budget, "seed": seed + 100 + g,
                             "job": "merge", "waits_all": True})
        replies = yield requests
        partial = []
        for names, request, reply in zip(groups, requests, replies):
            report = extract_report(reply["final_text"]) if reply["stop_reason"] == "stop" else None
            calls.append({"stage": "key_merger", "customers": names,
                          "messages": request["messages"], **reply,
                          "status": reply_status(reply, report), "report": report})
            partial.append((f"Customers {', '.join(names)}", report))
        if reconstruct_prompt.count("Combine the reports") != 1:
            raise ValueError("reconstructor prompt changed; cannot place the key-split rule")
        prediction, status = yield from reconstruct_steps(
            problem, instruction, partial, budget, seed + 200, calls,
            reconstruct_prompt.replace("Combine the reports", KEY_RECONSTRUCT_RULE.strip()
                                       + " Combine the reports"))
    else:
        prediction, status = yield from merge_steps(problem, instruction, reports, budget, seed,
                                                    calls, True, (reconstruct_prompt, merge_prompt),
                                                    FAN_IN, per=per)
    fields = {**report_fields(calls), "instruction": instruction}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def read_stream(request, *, deadline_seconds=None):
    """Read a streamed completion into the shape of a plain one, with when the first token came.

    The first token is the first chunk carrying any text or thinking, so the time to it covers
    queueing and reading the prompt, and the time after it is decoding.
    """
    content, reasoning, first = [], [], None
    data = {"choices": [{"message": {}, "finish_reason": None}], "usage": None}
    deadline = time.monotonic() + deadline_seconds if deadline_seconds is not None else None
    http_start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("stream exceeded its request deadline")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if "error" in chunk:
                data["choices"][0]["finish_reason"] = "error"
                data["error"] = chunk["error"]
                break
            data["id"] = chunk.get("id", data.get("id"))
            data["provider"] = chunk.get("provider", data.get("provider"))
            if chunk.get("model"):
                data["served_model"] = chunk["model"]
            if chunk.get("usage"):
                data["usage"] = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                text, thought = delta.get("content") or "", delta.get("reasoning") or ""
                if (text or thought) and first is None:
                    first = time.perf_counter()
                content.append(text)
                reasoning.append(thought)
                if choice.get("finish_reason"):
                    data["choices"][0]["finish_reason"] = choice["finish_reason"]
    data["http_stream_seconds"] = round(time.perf_counter() - http_start, 4)
    data["http_first_token_seconds"] = None if first is None else round(first - http_start, 4)
    if data["usage"] is None and data["choices"][0]["finish_reason"] != "error":
        raise ValueError("stream ended without usage")
    data["choices"][0]["message"]["content"] = "".join(content)
    data["reasoning_chars"] = len("".join(reasoning))
    return data, first


def code_steps(problem, budget, seed, workers):
    """Reference only: workers follow the correct instruction on width / workers stores each,
    and code merges their reports, so the critical path is one worker."""
    per = len(problem["stores"]) // workers
    work_prompt = bundle_prompts(per)[1]
    bundled = {**problem, "stores": ["\n\n".join(problem["stores"][g * per:(g + 1) * per])
                                     for g in range(workers)]}
    calls = []
    reports = yield from worker_steps(bundled, problem["oracle_instruction"], budget, seed, calls,
                                      work_prompt)
    prediction = merge_reports(problem, reports)
    fields = report_fields(calls)
    if prediction is None:
        fields["status"] = "bad_report"
    return finish(problem, budget, calls, prediction, **fields)


def endpoint_limits(model, provider):
    """The endpoint's context window and largest completion, from OpenRouter's public listing."""
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    with urllib.request.urlopen(url, timeout=60) as response:
        endpoints = json.load(response)["data"]["endpoints"]
    for e in endpoints:
        if e.get("tag") == provider:
            return e["context_length"], e.get("max_completion_tokens") or e["context_length"]
    raise ValueError(f"{model} has no endpoint {provider}; it has "
                     f"{', '.join(e.get('tag') or '?' for e in endpoints)}")


class QwenChat(OpenRouterChat):
    """OpenRouterChat for Qwen3: its chat template, its sampling, and thinking on, off, or unset.

    thinking None sends no reasoning setting, for models that have no switch.
    """

    def __init__(self, model, provider, key, tokenizer_path, concurrency, thinking, stream=True,
                 deadline=REQUEST_DEADLINE):
        super().__init__(model, provider, key, tokenizer_path, concurrency)
        self.thinking, self.stream, self.deadline = thinking, stream, deadline
        self.context, self.max_output = endpoint_limits(model, provider)

    def post_stream(self, body):
        """post() for a streamed reply: the reply, its seconds, and seconds to the first token."""
        payload = json.dumps({**body, "stream": True}).encode()
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        for attempt in range(8):
            began = time.perf_counter()
            try:
                request = urllib.request.Request(API_URL, payload, headers)
                data, first = self.fetchers.submit(read_stream, request).result(
                    timeout=self.deadline)
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:500]
                if error.code not in RETRY_CODES:
                    raise RuntimeError(f"OpenRouter HTTP {error.code}: {detail}") from error
                problem = f"HTTP {error.code}: {detail}"
            except (OSError, http.client.HTTPException, ValueError) as error:
                problem = repr(error)
            else:
                if data["choices"][0].get("finish_reason") != "error":
                    ended = time.perf_counter()
                    return (data, round(ended - began, 2),
                            None if first is None else round(first - began, 2), attempt)
                problem = json.dumps(data.get("error"))[:500]
            wait = min(60, 2 ** attempt)
            print(f"Retrying in {wait}s after {problem}", flush=True)
            time.sleep(wait)
        raise RuntimeError(f"OpenRouter failed 8 times; last error: {problem}")

    def count(self, messages):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n"
                       for m in messages) + "<|im_start|>assistant\n"
        if self.thinking is False:
            text += "<think>\n\n</think>\n\n"
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def call(self, request):
        cap, seed = request["cap"], request["seed"]
        local_input = self.count(request["messages"])
        natural = min(self.context - local_input - MARGIN, self.max_output)
        room = min(cap - local_input, natural)
        # Whether the request's cap, rather than the endpoint, set the room for this call.
        cap_bound = cap - local_input < natural
        if room <= 0:
            now = time.time()
            return {"stop_reason": "prompt_too_long", "required_input_tokens": local_input,
                    "final_text": "", "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                    "reasoning_tokens": 0, "budget": cap, "cap_bound": cap_bound,
                    "sampling_seed": seed, "seconds": 0.0, "call_seconds": 0.0,
                    "first_token_seconds": None, "started_at": now, "ended_at": now}
        body = {"model": self.model, "messages": request["messages"], "max_tokens": room,
                "seed": seed, **SAMPLING[self.thinking is not False],
                "provider": {"order": [self.provider], "allow_fallbacks": False,
                             "require_parameters": True}}
        if self.thinking is not None:
            body["reasoning"] = {"enabled": self.thinking}
        started = time.time()
        if self.stream:
            body["usage"] = {"include": True}
            data, seconds, first, retries = self.post_stream(body)
        else:
            (data, seconds), first, retries = self.post(body), None, None
        ended = time.time()
        choice, usage = data["choices"][0], data["usage"]
        reason = choice.get("finish_reason")
        details = usage.get("completion_tokens_details") or {}
        return {
            "stop_reason": {"stop": "stop", "length": "length_limit"}.get(reason, reason),
            "final_text": (choice["message"].get("content") or "").strip(),
            "input_tokens": usage["prompt_tokens"], "local_input_tokens": local_input,
            # completion_tokens includes the thinking tokens, which reasoning_tokens counts.
            "output_tokens": usage["completion_tokens"],
            "reasoning_tokens": details.get("reasoning_tokens") or 0,
            "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
            "budget": cap, "cap_bound": cap_bound, "max_tokens": room, "sampling_seed": seed,
            # seconds is the successful attempt; call_seconds adds failed attempts and waits.
            "seconds": seconds, "call_seconds": round(ended - started, 2),
            "first_token_seconds": first, "retries": retries,
            "http_stream_seconds": data.get("http_stream_seconds"),
            "http_first_token_seconds": data.get("http_first_token_seconds"),
            "started_at": started, "ended_at": ended, "generation_id": data.get("id"),
            "model": self.model, "provider": data.get("provider"),
        }


def tokenizer_file():
    path = Path.home() / ".cache" / "small-multi-agents" / "qwen3-tokenizer.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOKENIZER_URL, path)
    return path


def parents(g, width, previous):
    """The calls that call g of a round waited for, given the previous round's call ids.

    In these solvers a round as wide as ceil(previous / FAN_IN) is a merge level, where call g
    merges reports g * FAN_IN onward (merge_steps groups them so); any other round waited for
    the whole previous round.
    """
    if previous and width == math.ceil(len(previous) / FAN_IN):
        return previous[g * FAN_IN:(g + 1) * FAN_IN]
    return list(previous)


def dag_path(calls, weight):
    """The longest chain of calls by weight, each starting once all its parents have finished."""
    finished = {}
    for c in calls:
        finished[c["call_id"]] = max((finished[p] for p in c["parents"]), default=0) + weight(c)
    return max(finished.values(), default=0)


def decode_seconds(c):
    """A call's seconds after its first token, or all its seconds when that was not measured."""
    first = c.get("first_token_seconds")
    return c["seconds"] - first if first is not None else c["seconds"]


# Each time measure of a run, from its calls laid out by round and by dependency.
TIME_MEASURES = {
    # Slowest call per round, summed: every call of a round waits for the whole last round.
    "round_seconds": lambda rounds, calls: sum(max(c["seconds"] for c in rs) for rs in rounds),
    # Critical path through the dependency graph, with each call's successful attempt.
    "dag_seconds": lambda rounds, calls: dag_path(calls, lambda c: c["seconds"]),
    # The same path, with failed attempts and retry waits included.
    "dag_call_seconds": lambda rounds, calls: dag_path(calls, lambda c: c.get("call_seconds", c["seconds"])),
    # The path with only decoding time, leaving out queueing and reading the prompt.
    "dag_decode_seconds": lambda rounds, calls: dag_path(calls, decode_seconds),
    # The path with only time to first token: queueing and reading the prompt.
    "dag_first_token_seconds": lambda rounds, calls: dag_path(
        calls, lambda c: c.get("first_token_seconds") or 0),
    # First call sent to last reply received, from the calls' own clocks.
    "span_seconds": lambda rounds, calls: max(c["ended_at"] for c in calls) - min(c["started_at"] for c in calls),
    # Ord's ideal time: output tokens, slowest call per round, summed.
    "ideal_time": lambda rounds, calls: sum(max(c["output_tokens"] for c in rs) for rs in rounds),
    "dag_output_tokens": lambda rounds, calls: dag_path(calls, lambda c: c["output_tokens"]),
    # Prompt and output tokens on the critical path, for when reading a prompt is not free.
    "dag_tokens": lambda rounds, calls: dag_path(calls, lambda c: c["total_tokens"]),
}


def run_limited(steps, chat, problem, limit):
    """Run a solver's rounds, timing the whole run, and stop it once it spends limit tokens.

    Calls in the round that would cross the limit get only their share of what is left; if
    the run reaches the limit it is logged as a failure with status safety_limit. Every call
    gets an id, its round, and the ids of the calls it waited for, and the run gets each of
    TIME_MEASURES.
    """
    began = time.perf_counter()
    rounds, replies, spent = [], None, 0
    while True:
        try:
            requests = steps.send(replies)
        except StopIteration as done:
            result = done.value
            break
        share = (limit - spent) // len(requests)
        requests = [{**r, "cap": min(r["cap"], share)} for r in requests]
        replies = chat.generate(requests)
        previous = [c["call_id"] for c in rounds[-1]] if rounds else []
        first_id = sum(len(rs) for rs in rounds)
        for g, (request, reply) in enumerate(zip(requests, replies)):
            reply.update(call_id=first_id + g, round=len(rounds),
                         parents=list(previous) if request.get("waits_all")
                         else parents(g, len(replies), previous))
        rounds.append(replies)
        spent += sum(r["total_tokens"] for r in replies)
        squeezed = any(r["stop_reason"] in ("length_limit", "prompt_too_long") and r["cap_bound"]
                       for r in replies)
        if spent >= limit or squeezed or share <= 0:
            steps.close()
            calls = [r for rs in rounds for r in rs]
            result = finish(problem, limit, calls, None, status="safety_limit")
            break
    result["rounds"] = len(rounds)
    result["wall_seconds"] = round(time.perf_counter() - began, 2)
    calls = [c for rs in rounds for c in rs]
    for name, measure in TIME_MEASURES.items():
        result[name] = round(measure(rounds, calls), 2) if calls else 0
    if calls and all(c.get("http_stream_seconds") is not None for c in calls):
        result["http_round_seconds"] = round(sum(max(c["http_stream_seconds"] for c in rs)
                                                 for rs in rounds), 4)
    result["critical_seconds"] = result["round_seconds"]
    result["critical_output_tokens"] = result["ideal_time"]
    return result


def problem_id(problem):
    return f"w{problem['width']}-g{problem['group_id']}-{problem['question_type']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problems", type=Path, help="JSONL file from generate_ledger.py")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--system", choices=("single", "tree", "tree_notrace", "tree_split",
                                             "tree_split_notrace", "tree_code"), required=True,
                        help="tree_code is a reference: the correct instruction, merged by code")
    parser.add_argument("--workers", nargs="+", type=int, default=[1],
                        help="tree workers N, one run per N (single is always N=1)")
    parser.add_argument("--seeds", type=int, required=True, help="seed indices 0..SEEDS-1")
    parser.add_argument("--first-seed", type=int, default=0, help="first seed index to run")
    parser.add_argument("--model", required=True, help="OpenRouter model ID, such as qwen/qwen3-14b")
    parser.add_argument("--provider", default="deepinfra/fp8/priority",
                        help="OpenRouter endpoint tag; requests never fall back to another")
    parser.add_argument("--thinking", choices=("on", "off", "none"), required=True,
                        help="none for models without a thinking switch")
    parser.add_argument("--safety-limit", type=int, default=200_000,
                        help="total tokens at which a run stops and counts as failed")
    parser.add_argument("--inflight", type=int, default=64,
                        help="calls in flight at once; problems run in parallel up to this many "
                             "calls (inflight // N for a tree), so every system sees the same load")
    parser.add_argument("--first-problems", type=int,
                        help="run only the first this many problems, as for a latency calibration "
                             "with --inflight 1")
    parser.add_argument("--serial", action="store_true",
                        help="send every call alone, a tree's workers too, for a latency "
                             "calibration; the logged times then do not show parallel work")
    parser.add_argument("--no-stream", action="store_true",
                        help="plain replies, without the time to the first token")
    parser.add_argument("--resume", action="store_true",
                        help="continue existing logs, skipping finished problems")
    parser.add_argument("--request-deadline", type=float, default=REQUEST_DEADLINE,
                        help="seconds before a call is abandoned and retried; a reply that loops "
                             "to the output limit can need more than the default")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY")
    if args.system == "single" and args.workers != [1]:
        parser.error("--workers is for the tree systems")
    problems = read_problems(args.problems)[:args.first_problems]
    thinking = {"on": True, "off": False, "none": None}[args.thinking]
    # A tree's widest round is its N workers, so N calls per problem at most.
    chat = QwenChat(args.model, args.provider, key, tokenizer_file(),
                    1 if args.serial else max(args.inflight, max(args.workers)), thinking,
                    stream=not args.no_stream, deadline=args.request_deadline)
    short = args.model.split("/")[-1]
    config = f"{args.system}/{short}/{args.thinking}"
    lock = threading.Lock()
    for n in args.workers:
        for k in range(args.first_seed, args.seeds):
            base = 42 + SEED_STRIDE * k
            path = args.out_dir / args.system / f"{short}_{args.thinking}" / f"n{n}" / f"seed{k}.jsonl"
            settings = {"config": config, "N": n, "seed": k, "sampling_base": base,
                        "model": args.model, "provider": args.provider,
                        "safety_limit": args.safety_limit, "sampling": SAMPLING[thinking is not False],
                        "inflight": 1 if args.serial else args.inflight, "stream": not args.no_stream,
                        "backend": "openrouter"}
            if args.serial:
                # Only serial runs carry the key, so earlier logs still resume.
                settings["serial"] = True
            finished = resume_log(path, settings, args.resume, key=problem_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            remaining = [p for p in problems if problem_id(p) not in finished]
            print(f"=== {config} N={n} seed {k}, {len(remaining)} problems", flush=True)

            def solve(p):
                if args.system == "single":
                    steps = single_steps(p, UNCAPPED, base, TRACE_ANSWER_PROMPT)
                elif args.system == "tree_code":
                    steps = code_steps(p, UNCAPPED, base, n)
                else:
                    merge = {"tree": "trace", "tree_notrace": "notrace", "tree_split": "split",
                             "tree_split_notrace": "split_notrace"}
                    steps = tree_steps(p, UNCAPPED, base, n, merge[args.system])
                return run_limited(steps, chat, p, args.safety_limit)

            with ThreadPoolExecutor(1 if args.serial else max(1, args.inflight // n)) as pool:
                futures = {pool.submit(solve, p): p for p in remaining}
                for future in as_completed(futures):
                    r = future.result()
                    result = {**r, **settings, "problem_id": problem_id(futures[future]),
                              "final_answer": r["prediction"]}
                    with lock:
                        with path.open("a", encoding="utf-8") as log:
                            print(json.dumps(result), file=log)
                    print(f"{result['problem_id']}: {result['status']}, {result['total_tokens']} "
                          f"tokens, {result['wall_seconds']}s wall, {result['dag_seconds']}s "
                          f"critical path, {result['ideal_time']} ideal", flush=True)


if __name__ == "__main__":
    main()
