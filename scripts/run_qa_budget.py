"""Run the frozen long-document MuSiQue pilot with shared input-plus-output budgets."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

from run_qa import ANSWER, answer_score, parse, passages, steps
from run_qa_handoff import GEMMA, QWEN, HandoffChat, ROOT, SEED, SequentialReaders, digest
from run_wide import SAMPLING, run_problem

BUDGETS = (14000, 18000, 22000, 26000)
LIMITS = {"plan": 128, "reader_0": 384, "reader_1": 384, "answer": 128}
DATA = ROOT / "results" / "qa_length" / "cases.jsonl.gz"
STOP_WORDS = set("a an and are as at be by did do does for from had has have in is it of on or that the their these they this to was were what when where which who with".split())


def terms(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in STOP_WORDS]


def rank_documents(case, draft):
    """Prioritize cited documents, then score terms from the question and draft."""
    docs = case["documents"]
    weights = Counter(terms(draft))
    for term in terms(case["question"]):
        weights[term] += 3
    frequencies = {}
    for key, doc in docs.items():
        counts = Counter(terms(doc["text"]))
        for term in terms(doc["title"]):
            counts[term] += 4
        frequencies[key] = counts
    n = len(docs)
    idf = {w: math.log((n+1)/(1+sum(w in f for f in frequencies.values()))) for w in weights}
    cited = set(re.findall(r"\bD\d+\b", draft.upper()))
    def priority(key):
        counts = frequencies[key]
        score = sum(weights[w] * idf[w] * counts[w] / (counts[w]+2) for w in weights)
        return (key in cited, score)
    return sorted(docs, key=priority, reverse=True)


def review_messages(case, draft, ids, full):
    instruction = ("Reread the passages and check your answer against the evidence. "
                   if full else "Only a subset of passages fits on this second reading. "
                   "Check your first answer against these passages. ")
    prompt = (f"Your answer from your first reading:\n{draft}\n\n{instruction}"
              f"Keep or revise your answer as warranted.\n\nQuestion: {case['question']}\n\n"
              + passages(case, ids))
    return [{"role": "system", "content": ANSWER}, {"role": "user", "content": prompt}]


def select_review(case, draft, ranking, chat, remaining, sizes):
    ids = list(case["documents"])
    full = review_messages(case, draft, ids, True)
    max_input = remaining - LIMITS["answer"]
    if chat.count(full) <= max_input:
        return ids, full
    # Estimate using isolated passage sizes, then verify the entire templated prompt.
    # Keep selected passages intact and restore their original presentation order.
    chosen = set()
    room = max_input - chat.count(review_messages(case, draft, [], False))
    for key in ranking:
        if sizes[key] <= room:
            chosen.add(key)
            room -= sizes[key]
    ids = [k for k in ids if k in chosen]
    msgs = review_messages(case, draft, ids, False)
    while ids and chat.count(msgs) > max_input:
        last = next(k for k in reversed(ranking) if k in ids)
        ids.remove(last)
        msgs = review_messages(case, draft, ids, False)
    return ids, msgs


class Budget:
    """Debit every call, including cached ones. Cache only identical API requests."""
    def __init__(self, limit, chat, cache):
        self.limit = limit
        self.chat = chat
        self.cache = cache
        self.spent = 0
        self.trace = []

    def generate(self, requests):
        replies = []
        for request in requests:
            messages, stage = request["messages"], request["stage"]
            prompt = self.chat.count(messages)
            allowance = min(LIMITS[stage], self.limit-self.spent-prompt)
            if allowance <= 0:
                reply = dict(stop_reason="prompt_too_long", final_text="", required_input_tokens=prompt,
                             input_tokens=0, output_tokens=0, total_tokens=0, seconds=0)
                self.trace.append(dict(stage=stage, generation=None, **reply))
            else:
                payload = json.dumps([messages, request["seed"], allowance], ensure_ascii=False)
                signature = hashlib.sha256(payload.encode()).hexdigest()
                if signature not in self.cache:
                    call = self.chat.call({**request, "cap": prompt+allowance})
                    if call["input_tokens"] != prompt or not call.get("generation_id"):
                        raise ValueError("Provider input count or receipt mismatch")
                    self.cache[signature] = call
                reply = self.cache[signature]
                self.trace.append(dict(stage=stage, generation=signature))
            self.spent += reply["total_tokens"]
            assert self.spent <= self.limit
            replies.append(reply)
        return replies


class Team:
    def __init__(self, case, budget):
        self.case, self.budget = case, budget

    def generate(self, requests):
        if len(requests) == 1:
            return self.budget.generate(requests)
        groups = self.case["layouts"]["split"]
        source = next(i for i, group in enumerate(groups) if self.case["support"][0] in group)
        request = requests[source]
        first, = self.budget.generate([request])
        history = {"calls": [{**first, "stage": request["stage"]}]}
        return SequentialReaders(self.case, history, self.budget).generate(requests)


def evaluate(case, model, chat, metadata):
    cache = {}
    docs = list(case["documents"])
    sizes = {k: len(chat.tokenizer.encode(passages(case, [k])+"\n\n",
                                         add_special_tokens=False).ids) for k in docs}
    scenarios = []
    for cap in BUDGETS:
        single = Budget(cap, chat, cache)
        first_req, = next(steps(case, "single", cap, SEED))
        draft, = single.generate([first_req])
        assert draft["stop_reason"] != "prompt_too_long"
        ranking = rank_documents(case, draft["final_text"])
        selected, messages = select_review(case, draft["final_text"], ranking, chat,
                                            cap-single.spent, sizes)
        draft_tokens = single.spent
        if selected:
            final, = single.generate([{**first_req, "messages": messages}])
        else:
            final = draft
        team = Budget(cap, chat, cache)
        result = run_problem(steps(case, "planned_split", cap, SEED), Team(case, team))
        outputs = {"draft": draft["final_text"], "single": final["final_text"],
                   "split": result["calls"][-1]["final_text"]}
        scores = {}
        for method, text in outputs.items():
            prediction, _, _ = parse(text)
            em, f1 = answer_score(prediction, case["answers"])
            scores[method] = dict(text=text, strict_em=em, token_f1=f1)
        scenarios.append(dict(cap=cap, review_ids=selected, single_tokens=single.spent,
                              draft_tokens=draft_tokens, split_tokens=team.spent, scores=scores,
                              single_calls=single.trace, split_calls=team.trace))
    return dict(**metadata, id=case["id"], model=model, generations=cache, scenarios=scenarios)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gemma-tokenizer", type=Path, required=True)
    p.add_argument("--qwen-tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT/"results"/"qa_budget"/"runs")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    metadata = dict(data_sha256=digest(DATA), code_sha256=digest(Path(__file__)),
                    sampling=SAMPLING, seed=SEED,
                    tokenizers=[digest(a.gemma_tokenizer), digest(a.qwen_tokenizer)],
                    dependencies={name:digest(ROOT/name) for name in
                                  ("run_qa.py", "run_qa_handoff.py", "run_wide.py")})
    source_row = json.loads((DATA.parent/"runs.jsonl").open().readline())
    assert metadata["tokenizers"] == [source_row["gemma_tok_sha256"], source_row["qwen_tok_sha256"]]
    assert source_row["inputs_sha256"] == metadata["data_sha256"]
    with gzip.open(DATA, "rt") as f:
        cases = [c for c in map(json.loads,f) if c["length"] == "long"]
    assert len({c["id"] for c in cases}) == len(cases) == 30
    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out.parent/".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = []
    for case in cases:
        for model in (GEMMA,QWEN):
            path = a.out/(model.split("/")[1]+"--"+case["id"]+".json")
            if path.exists():
                record = json.loads(path.read_text())
                if (any(record[k] != v for k,v in metadata.items()) or
                    [s["cap"] for s in record["scenarios"]] != list(BUDGETS)):
                    raise ValueError("Existing run settings differ")
            else:
                pending.append((case, model, path))
    if not pending:
        return
    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    clients = {m:HandoffChat(m,key,t,a.jobs) for m,t in
               ((GEMMA,a.gemma_tokenizer),(QWEN,a.qwen_tokenizer))}
    random.Random(2823).shuffle(pending)
    with ThreadPoolExecutor(a.jobs) as pool:
        futures = {pool.submit(evaluate,c,m,clients[m],metadata):path for c,m,path in pending}
        for i, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            record = future.result()
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(record,ensure_ascii=False)+"\n")
            tmp.replace(path)
            print(f"Completed {60-len(pending)+i}/60 model-question pairs",flush=True)
    for chat in clients.values():
        chat.pool.shutdown()
        chat.fetchers.shutdown()


if __name__ == "__main__":
    main()
