import argparse
import json

import run_solo_ladders as solo

shared = solo.shared
ROOT = solo.OUT.with_name(solo.OUT.name + "-cloudflare")
CONFIG = "single/gemma-4-26b-a4b-it/off"
MODEL = "google/gemma-4-26b-a4b-it"
ROUTE = "cloudflare"


class CloudflareChat(solo.SoloChat):
    expected_provider = "cloudflare"


def main():
    parser = argparse.ArgumentParser(description="Run a supplemental matched solo baseline")
    parser.add_argument("--qwen32", action="store_true", help="run Qwen3-32B instead of Cloudflare Gemma")
    qwen = parser.parse_args().qwen32
    primary_root = solo.OUT
    root, config, model, route = (
        (primary_root.with_name(primary_root.name + "-qwen32"), "single/qwen3-32b/off",
         "qwen/qwen3-32b", "deepinfra/fp8/priority") if qwen else (ROOT, CONFIG, MODEL, ROUTE))
    manifest = json.loads((solo.OUT / "manifest.json").read_text())
    settings = shared.swarm_settings()
    if manifest["swarm"] != settings:
        raise ValueError("The primary solo run used different swarm settings")
    context, max_output = settings["context"], settings["max_output"]
    if qwen:
        max_output = min(max_output, 16384)
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    with shared.urllib.request.urlopen(url, timeout=60) as response:
        endpoint, = [item for item in json.load(response)["data"]["endpoints"] if item["tag"] == route]
    required = set(shared.SAMPLING) | {"max_tokens", "seed", "reasoning"}
    if (endpoint["context_length"] < context or endpoint["max_completion_tokens"] < max_output
            or not required.issubset(endpoint["supported_parameters"])):
        raise ValueError(f"{route} does not support the configured limits and parameters")
    auth = shared.api_key()
    problems = shared.load_corpus()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        shared.fcntl.flock(lock, shared.fcntl.LOCK_EX | shared.fcntl.LOCK_NB)
        factory = solo.SoloChat if qwen else CloudflareChat
        chat = factory("qwen" if qwen else "gemma", model, route, auth, context, max_output, False)
        try:
            solo.OUT = root / "pilot"
            solo.collect(config, chat, problems[:1], 0, 0)
            print(f"{config} pilot saved; waiting for the primary sweep before timed trials", flush=True)
            with (primary_root / "run.lock").open("a") as primary:
                shared.fcntl.flock(primary, shared.fcntl.LOCK_EX)
                solo.OUT = root
                for block in range(8):
                    for seed in range(3):
                        solo.collect(config, chat, problems[block::8], seed, block)
                solo.figures.main(
                    solo_root=primary_root / "single",
                    extra_solo=solo.figures.supplemental_baselines(primary_root),
                    swarm_root=shared.OUT)
        finally:
            chat.pool.shutdown()
            chat.fetchers.shutdown()
    print(f"COMPLETE: 300 {config} trials and updated plots", flush=True)


if __name__ == "__main__":
    main()
