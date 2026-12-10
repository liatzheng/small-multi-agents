import concurrent.futures as futures
import json
import threading
from functools import partial
from pathlib import Path

import run_swarm_scaling as shared
import plot_swarm_scaling_ratios as figures

OUT = shared.OUT.with_name(shared.OUT.name + "-solo")
LADDERS = {
    "qwen": {
        "qwen3-14b": ("fp8", False),
        "qwen3-30b-a3b": ("fp8", False),
        "qwen3-32b": ("fp8", False),
        "qwen3-235b-a22b-2507": ("fp8", None),
    },
    "gemma": {
        "gemma-3-4b-it": ("bf16", None),
        "gemma-3-12b-it": ("bf16", None),
        "gemma-3-27b-it": ("fp8", None),
        "gemma-4-26b-a4b-it": ("fp8", False),
        "gemma-4-31b-it": ("fp8", False),
    },
}


class SoloChat(shared.MatchedChat):
    def __init__(self, family, model, route, auth, context, max_output, thinking):
        assets = None
        if family == "gemma":
            folder = "26b" if "26b" in model else "31b" if "31b" in model else "gemma3"
            assets = shared.GEMMA_ASSETS.with_name(folder)
        tokenizer = assets / "tokenizer.json" if assets else shared.ref.tokenizer_file()
        shared.ref.OpenRouterChat.__init__(self, model, route, auth, tokenizer, shared.INFLIGHT)
        self.context, self.max_output = context, max_output
        self.thinking, self.stream = thinking, True
        self.details = threading.local()
        if assets:
            env = shared.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                       extensions=["jinja2.ext.loopcontrols"])
            env.globals["raise_exception"] = shared.invalid_template
            self.template = env.from_string((assets / "chat_template.jinja").read_text())

    def count(self, messages):
        if hasattr(self, "template"):
            return shared.GemmaChat.count(self, messages)
        return shared.ref.QwenChat.count(self, messages)


def endpoint(model, precision, thinking, context, max_output):
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    with shared.urllib.request.urlopen(url, timeout=60) as response:
        endpoints = json.load(response)["data"]["endpoints"]
    required = set(shared.SAMPLING) | {"max_tokens", "seed"}
    if thinking is not None:
        required.add("reasoning")
    for tag in (f"deepinfra/{precision}/priority", f"deepinfra/{precision}"):
        for candidate in endpoints:
            if (candidate["tag"] == tag and required.issubset(candidate["supported_parameters"])
                    and candidate["context_length"] >= context
                    and (candidate.get("max_completion_tokens") or candidate["context_length"]) >= max_output):
                return candidate
    raise ValueError(f"{model}: no pinned DeepInfra {precision} route supports all swarm settings")


def solve(chat, settings, block, problem):
    steps = shared.ref.single_steps(problem, shared.ref.UNCAPPED, settings["sampling_base"],
                                    shared.ref.TRACE_ANSWER_PROMPT)
    row = shared.ref.run_limited(steps, chat, problem, shared.LIMIT)
    if any(call["reasoning_tokens"] for call in row["calls"]):
        raise ValueError("Unexpected reasoning tokens")
    return {**row, **settings, "problem_id": shared.ref.problem_id(problem), "block": block}


def collect(config, chat, problems, seed, block):
    system, slug, mode = config.split("/")
    path = OUT / system / f"{slug}_{mode}" / "n1" / f"seed{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(config=config, N=1, seed=seed, model=chat.model, provider=chat.provider,
                    sampling_base=42 + shared.ref.SEED_STRIDE * seed, sampling=shared.SAMPLING,
                    retry_policy=shared.RETRY, inflight=shared.INFLIGHT, context=chat.context,
                    max_output=chat.max_output, safety_limit=shared.LIMIT,
                    timer="http_stream_seconds", corpus_sha256=shared.CORPUS_HASH)
    done = shared.ref.resume_log(path, settings, True, key=shared.ref.problem_id)
    pending = [problem for problem in problems if shared.ref.problem_id(problem) not in done]
    if not pending:
        return
    print(f"START {config} seed={seed} block={block} remaining={len(pending)}", flush=True)
    with futures.ThreadPoolExecutor(shared.INFLIGHT) as pool, path.open("a") as stream:
        jobs = [pool.submit(partial(solve, chat, settings, block), problem) for problem in pending]
        for job in futures.as_completed(jobs):
            stream.write(json.dumps(job.result(), separators=(",", ":")) + "\n")
            stream.flush()


def main():
    swarm = json.loads((shared.OUT / "manifest.json").read_text())["settings"]
    for filename, digest in swarm["sources"].items():
        if shared.hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Swarm source changed: {filename}")
    if shared.hashlib.sha256(shared.CORPUS.read_bytes()).hexdigest() != swarm["corpus_sha256"]:
        raise ValueError("Swarm corpus changed")
    problems = shared.ref.read_problems(shared.CORPUS)
    context, max_output = swarm["context"], swarm["max_output"]
    routes, errors = {}, {}
    for family, ladder in LADDERS.items():
        for slug, (precision, thinking) in ladder.items():
            model = f"{'google' if family == 'gemma' else 'qwen'}/{slug}"
            config = f"single/{slug}/{'none' if thinking is None else 'off'}"
            try:
                route = endpoint(model, precision, thinking, context, max_output)["tag"]
                routes[config] = (family, model, route, thinking)
                print(f"READY {config}: {route}", flush=True)
            except ValueError as error:
                errors[config] = str(error)
                print(f"BLOCKED {config}: {error}", flush=True)
    if not routes:
        raise SystemExit("No compatible routes")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        shared.fcntl.flock(lock, shared.fcntl.LOCK_EX | shared.fcntl.LOCK_NB)
        manifest = OUT / "manifest.json"
        provenance = json.loads(json.dumps(dict(routes=routes, blocked=errors, swarm=swarm)))
        if manifest.exists() and json.loads(manifest.read_text()) != provenance:
            raise ValueError("Solo manifest changed")
        manifest.write_text(json.dumps(provenance, indent=2) + "\n")
        auth = shared.os.getenv("OPENROUTER_API_KEY") or shared.subprocess.check_output(
            ["/usr/bin/security", "find-generic-password", "-s", "OpenRouter", "-w"], text=True).strip()
        chats = {config: SoloChat(family, model, route, auth, context, max_output, thinking)
                 for config, (family, model, route, thinking) in routes.items()}
        try:
            configs = list(chats)
            for block in range(8):
                for seed in range(3):
                    offset = (3 * block + seed) % len(configs)
                    for config in configs[offset:] + configs[:offset]:
                        collect(config, chats[config], problems[block::8], seed, block)
        finally:
            for chat in chats.values():
                chat.pool.shutdown()
                chat.fetchers.shutdown()
        figures.main(solo_root=OUT / "single")
        print(f"COMPLETE: {len(routes) * 300} trials; {len(errors)} incompatible checkpoints", flush=True)


if __name__ == "__main__":
    main()
