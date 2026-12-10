"""Matched multi-seed replication of split readers versus a single agent with notes."""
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

from run_qa import steps
from run_qa_budget import LIMITS, Team
from run_qa_handoff import GEMMA, QWEN, HandoffChat, ROOT, digest
from run_qa_window import NOTES, TOTAL, USE_NOTES, WINDOW, document_request
from run_wide import SAMPLING, run_problem

SEEDS = (42,142,242)
LIMITS_TO_TEST = (384,768)
MODELS = (GEMMA,QWEN)
METHODS = ("sequential","split")
DEST = ROOT/"results"/"qa_replication"


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False)+"\n")
    temp.replace(path)


class Meter:
    def __init__(self, chat, note_limit, cache, checkpoint, replay=False):
        self.chat, self.note_limit = chat,note_limit
        self.cache, self.checkpoint, self.replay = cache,checkpoint,replay
        self.spent = 0
        self.trace = []

    def generate(self, requests):
        return [self.call(req) for req in requests]

    def call(self, req):
        stage = req["stage"]
        size = self.chat.count(req["messages"])
        limit = self.note_limit if stage.startswith("reader_") else LIMITS[stage]
        allowance = min(limit,WINDOW-size,TOTAL-self.spent-size)
        if allowance<=0:
            self.trace.append(dict(stage=stage,signature=None,required=size))
            return dict(stop_reason="unaffordable",final_text="",input_tokens=0,output_tokens=0,total_tokens=0,seconds=0)
        payload = json.dumps([req["messages"],req["seed"],allowance],ensure_ascii=False)
        sig = hashlib.sha256(payload.encode()).hexdigest()
        if sig not in self.cache:
            if self.replay:
                raise ValueError("Recorded request does not match replay")
            self.cache[sig] = self.chat.call({**req,"cap":size+allowance})
            self.checkpoint()
        reply = self.cache[sig]
        assert reply["input_tokens"]==reply["local_input_tokens"]==size
        assert reply["provider"]=="DeepInfra" and reply["model"]==self.chat.model
        assert reply["max_tokens"]==allowance and reply["sampling_seed"]==req["seed"]
        assert 0<=reply["output_tokens"]<=allowance and not reply["reasoning_tokens"]
        assert reply["total_tokens"]==size+reply["output_tokens"]<=WINDOW
        self.spent += reply["total_tokens"]
        assert self.spent<=TOTAL
        self.trace.append(dict(stage=stage,signature=sig))
        return reply


def run_method(case,seed,method,meter):
    if method=="split":
        run_problem(steps(case,"planned_split",TOTAL,seed),Team(case,meter))
    else:
        groups = case["layouts"]["split"]
        source = next(i for i,group in enumerate(groups) if case["support"][0] in group)
        first,second = groups[source],groups[1-source]
        note_req = document_request(case,first,f"reader_{source}",NOTES,seed=seed+source+1)
        notes = meter.call(note_req)["final_text"]
        prefix = f"{USE_NOTES}\n\nYour notes:\n{notes}\n\nSecond batch:\n"
        meter.call(document_request(case,second,prefix=prefix,seed=seed+3))
    return dict(limit=meter.note_limit,method=method,tokens=meter.spent,trace=meter.trace)


def run_case(case,model,seed,chat,path,settings,replay):
    partial = path.with_suffix(".partial")
    def checkpoint():
        save(partial,dict(settings=settings,calls=cache))
    if replay:
        recorded = json.loads(path.read_text())
        assert recorded["settings"]==settings
        cache = recorded["calls"]
    elif partial.exists():
        snapshot = json.loads(partial.read_text())
        assert snapshot["settings"]==settings
        cache = snapshot["calls"]
    else:
        cache = {}
    configs = [(n,m) for n in LIMITS_TO_TEST for m in METHODS]
    random.Random(f"{case['id']}|{model}|{seed}").shuffle(configs)
    scenarios = []
    for limit,method in configs:
        scenarios.append(run_method(case,seed,method,Meter(chat,limit,cache,checkpoint,replay)))
    record = dict(id=case["id"],model=model,seed=seed,settings=settings,calls=cache,scenarios=scenarios)
    if replay:
        assert recorded==record
    else:
        save(path,record)
        partial.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gemma-tokenizer",type=Path,required=True)
    p.add_argument("--qwen-tokenizer",type=Path,required=True)
    p.add_argument("--dir",type=Path,default=DEST)
    p.add_argument("--jobs",type=int,default=20)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--replay",action="store_true")
    a = p.parse_args()
    assert a.jobs>0
    corpus = a.dir/"cases.jsonl.gz"
    cases = list(map(json.loads,gzip.open(corpus,"rt")))
    assert len(cases)==len({c["id"] for c in cases})==60
    tokens = [a.gemma_tokenizer,a.qwen_tokenizer]
    settings = dict(window=WINDOW,budget=TOTAL,seeds=SEEDS,note_limits=LIMITS_TO_TEST,sampling=SAMPLING,
                    corpus=digest(corpus),code=digest(Path(__file__)),tokenizers=[digest(t) for t in tokens],
                    deps={f:digest(ROOT/f) for f in ("run_qa.py","run_wide.py","run_qa_budget.py",
                                                     "run_qa_handoff.py","run_qa_window.py")})
    settings = json.loads(json.dumps(settings))
    prior = json.loads(next((ROOT/"results"/"qa_window"/"runs").glob("*.json")).read_text())
    assert settings["tokenizers"]==prior["tokenizers"]
    jobs = []
    dest = a.dir/"runs"
    dest.mkdir(exist_ok=True)
    lock = os.open(dest,os.O_RDONLY)
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    for c in cases:
        groups = c["layouts"]["split"]
        assert len(groups[0])==len(groups[1])==10 and set(groups[0]).isdisjoint(groups[1])
        assert set(groups[0]+groups[1])==set(c["documents"])
        assert (c["support"][0] in groups[0]) != (c["support"][1] in groups[0])
        for m in MODELS:
            for seed in SEEDS:
                path = dest/f"{m.split('/')[1]}--{seed}--{c['id']}.json"
                if not a.replay and path.exists():
                    assert json.loads(path.read_text())["settings"]==settings
                else:
                    jobs.append((c,m,seed,path))
    key = "" if a.check or a.replay or not jobs else (os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: "))
    clients = {m:HandoffChat(m,key,t,a.jobs) for m,t in zip(MODELS,tokens)}
    try:
        if a.check:
            sizes,halves = [],[]
            for c in cases:
                for chat in clients.values():
                    full = chat.count(document_request(c,list(c["documents"]))["messages"])
                    assert full>WINDOW
                    sizes.append(full)
                    for g in c["layouts"]["split"]:
                        n = chat.count(document_request(c,g)["messages"])
                        assert n+768+128+64<WINDOW
                        halves.append(n)
            print(f"Full prompts {min(sizes)}–{max(sizes)}; half prompts {min(halves)}–{max(halves)}")
            return
        random.Random(79307).shuffle(jobs)
        with ThreadPoolExecutor(a.jobs) as pool:
            futures = [pool.submit(run_case,c,m,seed,clients[m],path,settings,a.replay) for c,m,seed,path in jobs]
            errors = []
            for i,f in enumerate(as_completed(futures),1):
                try:
                    f.result()
                except Exception as exc:
                    errors.append(exc)
                    print(f"Pair requires retry: {type(exc).__name__}: {str(exc)[:250]}", flush=True)
                if i%20==0 or i==len(jobs):
                    print(f"{360-len(jobs)+i}/360 model-question-seed pairs processed",flush=True)
            if errors:
                raise errors[0]
    finally:
        for chat in clients.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()
        os.close(lock)


if __name__=="__main__":
    main()
