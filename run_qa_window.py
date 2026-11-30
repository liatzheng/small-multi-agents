"""Compare single-agent chunking and a split-reader team under a per-call window."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

from run_qa import ANSWER, passages, steps
from run_qa_budget import DATA, LIMITS, Team, rank_documents
from run_qa_handoff import GEMMA, QWEN, HandoffChat, ROOT, SEED, digest
from run_wide import SAMPLING, run_problem

WINDOW = 7168
TOTAL = 14000
DEST = ROOT / "results" / "qa_window"
BUDGET_RUNS = ROOT / "results" / "qa_budget" / "runs"
NOTES = ("You are answering a question across two batches of documents. "
         "Read the first batch and write concise notes for yourself to use with the second. "
         "Preserve likely intermediate clues, names, dates, uncertain alternatives and passage IDs.")
USE_NOTES = ("You previously read the first ten documents. Use your notes and the remaining ten "
             "documents to answer the question.")


def request(stage, system, body, seed):
    return {"stage": stage, "messages": [{"role":"system", "content":system},
                                          {"role":"user", "content":body}], "seed":seed}


def document_request(case, ids, stage="answer", system=ANSWER, prefix="", seed=SEED+3):
    body = f"Question: {case['question']}\n\n{prefix}{passages(case,ids)}"
    return request(stage, system, body, seed)


class Meter:
    """Enforce both caps before each request, including exact replays."""
    def __init__(self, chat, previous=None):
        self.chat = chat
        self.previous = previous
        self.calls = []
        self.spent = 0

    def generate(self, requests):
        return [self.call(req) for req in requests]

    def call(self, req):
        stage = req["stage"]
        messages = req["messages"]
        size = self.chat.count(messages)
        max_out = min(LIMITS[stage], WINDOW-size, TOTAL-self.spent-size)
        if max_out < 1:
            raise ValueError(f"{stage} prompt exceeds window or remaining budget")
        payload = json.dumps([messages, req["seed"], max_out], ensure_ascii=False)
        signature = hashlib.sha256(payload.encode()).hexdigest()
        if self.previous is None:
            reply = self.chat.call({**req, "cap":size+max_out})
        else:
            # A replay requires identical rendered inputs, seed and maximum completion.
            reply = self.previous[signature]
        if (reply["input_tokens"] != size or reply["max_tokens"] != max_out or
                reply["sampling_seed"] != req["seed"] or reply["model"] != self.chat.model or
                reply["total_tokens"] != size+reply["output_tokens"] or
                not 0 <= reply["output_tokens"] <= max_out or not reply.get("generation_id")):
            raise ValueError("Inference metadata differs from the metered request")
        self.spent += reply["total_tokens"]
        self.calls.append({"stage":stage, "request_hash":signature, **reply})
        return reply


def one_window_ids(case, chat):
    # Use the question alone to rank all candidate documents. Restore manuscript order.
    chosen = set()
    for key in rank_documents(case, ""):
        ids = [k for k in case["documents"] if k in chosen or k == key]
        if chat.count(document_request(case, ids)["messages"]) + LIMITS["answer"] <= WINDOW:
            chosen.add(key)
    return [k for k in case["documents"] if k in chosen]


def evaluate(case, model, chat, manifest, check):
    source_path = BUDGET_RUNS / (model.split("/")[1]+"--"+case["id"]+".json")
    prior = json.loads(source_path.read_text())
    assert prior["id"] == case["id"] and prior["model"] == model
    assert all(prior[k] == manifest[k] for k in ("data_sha256","sampling","tokenizers","seed"))
    assert all(prior["dependencies"][k] == manifest["dependencies"][k] for k in prior["dependencies"])
    assert prior["code_sha256"] == manifest["dependencies"]["run_qa_budget.py"]
    baseline = next(s for s in prior["scenarios"] if s["cap"] == TOTAL)
    team = Meter(chat, prior["generations"])
    run_problem(steps(case,"planned_split",TOTAL,SEED), Team(case, team))
    assert [c["request_hash"] for c in team.calls] == [t["generation"] for t in baseline["split_calls"]]
    assert team.spent == baseline["split_tokens"]
    all_ids = list(case["documents"])
    full_size = chat.count(document_request(case, all_ids)["messages"])
    assert full_size > WINDOW
    groups = case["layouts"]["split"]
    source = next(i for i,group in enumerate(groups) if case["support"][0] in group)
    first, second = groups[source], groups[1-source]
    assert len(first)==len(second)==10 and set(first).isdisjoint(second)
    assert set(first+second)==set(all_ids) and case["support"][1] in second
    notes_request = document_request(case,first,"reader_"+str(source),NOTES,seed=SEED+source+1)
    def finish(notes):
        prefix = f"{USE_NOTES}\n\nYour notes:\n{notes}\n\nSecond batch:\n"
        return document_request(case, second, prefix=prefix)
    # Conservative allowance for tokenization at note boundaries; meter actual notes again.
    assert chat.count(notes_request["messages"])+384 <= WINDOW
    assert chat.count(finish("")["messages"])+384+128+16 <= WINDOW
    if check:
        return full_size, max(c["input_tokens"]+c["max_tokens"] for c in team.calls)

    sequential = Meter(chat)
    notes = sequential.call(notes_request)
    sequential.call(finish(notes["final_text"]))
    one = Meter(chat)
    chosen = one_window_ids(case,chat)
    assert 0 < len(chosen) < 20
    one.call(document_request(case,chosen))
    return dict(**manifest, id=case["id"], model=model, all_document_input=full_size,
                source_record_sha256=digest(source_path), source_ids=first, target_ids=second,
                one_window_ids=chosen, calls={"one_window":one.calls, "sequential":sequential.calls,
                                             "split":team.calls})


def read_cases():
    with gzip.open(DATA, "rt") as f:
        cases = [c for c in map(json.loads,f) if c["length"]=="long"]
    assert len(cases)==len({c["id"] for c in cases})==30
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gemma-tokenizer", type=Path, required=True)
    p.add_argument("--qwen-tokenizer", type=Path, required=True)
    p.add_argument("--dir", type=Path, default=DEST)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--check", action="store_true", help="Verify full and half prompt sizes and cached calls offline")
    a = p.parse_args()
    manifest = dict(window=WINDOW, total_budget=TOTAL, data_sha256=digest(DATA),
                    code_sha256=digest(Path(__file__)), seed=SEED, sampling=SAMPLING,
                    tokenizers=[digest(a.gemma_tokenizer),digest(a.qwen_tokenizer)],
                    dependencies={f:digest(ROOT/f) for f in
                                  ("run_qa.py","run_wide.py","run_qa_handoff.py","run_qa_budget.py")})
    dest = a.dir/"runs"
    dest.mkdir(exist_ok=True,parents=True)
    fd = os.open(dest, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    todo = []
    for case in read_cases():
        for model in (GEMMA,QWEN):
            path = dest/(model.split("/")[1]+"--"+case["id"]+".json")
            if not a.check and path.exists():
                old = json.loads(path.read_text())
                if not all(old[k]==v for k,v in manifest.items()):
                    raise ValueError(f"Run settings changed for {path.name}")
            else:
                todo.append((case,model,path))
    if not todo:
        return
    key = "" if a.check else (os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: "))
    clients = {m:HandoffChat(m,key,t,a.jobs) for m,t in
               ((GEMMA,a.gemma_tokenizer),(QWEN,a.qwen_tokenizer))}
    random.Random(2823).shuffle(todo)
    sizes = []
    try:
        with ThreadPoolExecutor(a.jobs) as pool:
            futures = {pool.submit(evaluate,c,m,clients[m],manifest,a.check):path for c,m,path in todo}
            for i, future in enumerate(as_completed(futures),1):
                result = future.result()
                if a.check:
                    sizes.append(result)
                else:
                    path = futures[future]
                    tmp = path.with_suffix(".part")
                    tmp.write_text(json.dumps(result,ensure_ascii=False)+"\n")
                    tmp.replace(path)
                    if i%10==0 or i==len(todo):
                        print(f"{60-len(todo)+i}/60 model-question pairs complete",flush=True)
        if a.check:
            print(f"{len(sizes)} pairs. Full inputs {min(s[0] for s in sizes)}–{max(s[0] for s in sizes)}. "
                  f"Largest reserved split call {max(s[1] for s in sizes)}.")
    finally:
        for client in clients.values():
            client.pool.shutdown()
            client.fetchers.shutdown()
        os.close(fd)


if __name__ == "__main__":
    main()
