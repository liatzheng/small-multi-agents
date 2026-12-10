import json
import sys
import http.client
import time
import urllib.error
import urllib.request

import run_solo_ladders as solo

shared = solo.shared
ref, SAMPLING, RETRY, retryable = shared.ref, shared.SAMPLING, shared.RETRY, shared.retryable
ROOT = solo.OUT.with_name(solo.OUT.name + "-cloudflare")
CONFIG = "single/gemma-4-26b-a4b-it/off"
MODEL = "google/gemma-4-26b-a4b-it"
ROUTE = "cloudflare"


class CloudflareChat(solo.SoloChat):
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
                if (data.get("provider") or "").lower() != "cloudflare" or data["reasoning_chars"]:
                    raise RuntimeError("Unexpected provider or reasoning content in response")
                self.details.trace = {"failed_attempts": failed, "cost_usd": data["usage"].get("cost"),
                                      "served_model": data.get("served_model")}
                return data, data["http_stream_seconds"], data["http_first_token_seconds"], attempt
            failed.append(dict(error=issue, seconds=round(time.monotonic()-since, 4), wait_s=wait))
            print(f"{self.model} attempt {attempt+1}: {issue}", flush=True)
            if attempt+1 < RETRY["attempts"]:
                time.sleep(wait)
        raise RuntimeError(f"Exhausted {len(failed)} attempts on {self.model}: {failed}")


def main():
    qwen = sys.argv[1:] == ["--qwen32"]
    root, config, model, route = (
        (solo.OUT.with_name(solo.OUT.name + "-qwen32"), "single/qwen3-32b/off",
         "qwen/qwen3-32b", "deepinfra/fp8/priority") if qwen else (ROOT, CONFIG, MODEL, ROUTE))
    primary_root = solo.OUT
    manifest = json.loads((solo.OUT / "manifest.json").read_text())
    settings = manifest["swarm"]
    for filename, digest in settings["sources"].items():
        if shared.hashlib.sha256(shared.Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Swarm source changed: {filename}")
    if shared.hashlib.sha256(shared.CORPUS.read_bytes()).hexdigest() != settings["corpus_sha256"]:
        raise ValueError("Swarm corpus changed")
    context, max_output = settings["context"], settings["max_output"]
    if qwen:
        max_output = 16384
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    with shared.urllib.request.urlopen(url, timeout=60) as response:
        endpoint, = [item for item in json.load(response)["data"]["endpoints"] if item["tag"] == route]
    required = set(shared.SAMPLING) | {"max_tokens", "seed", "reasoning"}
    if (endpoint["context_length"] < context or endpoint["max_completion_tokens"] < max_output
            or not required.issubset(endpoint["supported_parameters"])):
        raise ValueError(f"{route} does not support the configured limits and parameters")
    auth = shared.os.getenv("OPENROUTER_API_KEY") or shared.subprocess.check_output(
        ["/usr/bin/security", "find-generic-password", "-s", "OpenRouter", "-w"], text=True).strip()
    problems = shared.ref.read_problems(shared.CORPUS)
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
                extras = {CONFIG: (ROOT / "single", "Cloudflare; cross-provider")}
                if qwen:
                    extras[config] = (root / "single", "16,384 output-token cap")
                solo.figures.main(
                    solo_root=primary_root / "single", extra_solo=extras)
        finally:
            chat.pool.shutdown()
            chat.fetchers.shutdown()
    print(f"COMPLETE: 300 {config} trials and updated plots", flush=True)


if __name__ == "__main__":
    main()
