"""Compare two full readings with two split readers on longer versions of the fixed MuSiQue pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import gzip
import json
import os
from pathlib import Path
import random

from run_qa import steps
from run_qa_handoff import BUDGET, SEED, GEMMA, QWEN, PROVIDERS, PILOT, ROOT, QWEN_TOKENIZER_SHA, HandoffChat, SequentialReaders, digest
from run_qa_reread import SecondReading
from run_wide import SAMPLING, resume_log, run_problem


class LongerHandoff:
    def __init__(self, case, plan, chat):
        self.case, self.plan, self.chat = case, plan, chat
        self.source=next(i for i,g in enumerate(case["layouts"]["split"]) if case["support"][0] in g)

    def generate(self, requests):
        stage=requests[0]["stage"]
        if stage=="plan":
            return [self.plan]
        if stage=="answer":
            return self.chat.generate(requests)
        first=requests[self.source]
        report,=self.chat.generate([first])
        prior={"calls":[{**report,"stage":first["stage"]}]}
        return SequentialReaders(self.case,prior,self.chat).generate(requests)


def evaluate(case, model, method, plan, chat):
    if method=="handoff":
        run=LongerHandoff(case,plan,chat)
        result=run_problem(steps(case,"planned_split",BUDGET,SEED),run)
        calls=result["calls"]
        fresh=calls[1:]
        first=None
    else:
        first=run_problem(steps(case,"single",BUDGET,SEED),chat)
        result=run_problem(steps(case,"single",BUDGET,SEED),SecondReading(chat,first["calls"][0]))
        calls=first["calls"]+result["calls"]
        fresh=calls
    total=sum(c["total_tokens"] for c in calls)
    if total>BUDGET:
        raise ValueError("Combined token usage exceeded the cap")
    return {**result,"condition":method,"first_read":first,"model":model,"provider":PROVIDERS[model],
            "seed":SEED,"sampling":SAMPLING,"reasoning_enabled":False if model==QWEN else None,
            "length":case["length"],"budget":BUDGET,"total_tokens":total,
            "rounds":len(calls),"critical_seconds":sum(c["seconds"] for c in calls),
            "critical_output_tokens":sum(c["output_tokens"] for c in calls),
            "actual_cost_usd":sum(c["cost_usd"] for c in fresh if c.get("cost_usd") is not None)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    outdir=ROOT/"results"/"qa_length"
    p.add_argument("--cases",type=Path,default=outdir/"cases.jsonl.gz")
    p.add_argument("--output",type=Path,default=outdir/"runs.jsonl")
    p.add_argument("--gemma-tokenizer",type=Path,required=True)
    p.add_argument("--qwen-tokenizer",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=10)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.jobs<1 or digest(args.qwen_tokenizer)!=QWEN_TOKENIZER_SHA:
        p.error("Expected a positive jobs count and the pinned Qwen tokenizer")
    with gzip.open(args.cases,"rt",encoding="utf-8") as f:
        cases=list(map(json.loads,f))
    short={r["id"]:r for r in map(json.loads,(PILOT/"cases.jsonl").open()) if r["dataset"]=="musique"}
    handoff=PILOT/"handoff.jsonl"
    plans={(r["id"],r["model"]):r["calls"][0] for r in map(json.loads,handoff.open()) if r["condition"]=="parallel"}
    if (len(short)!=30 or len(cases)!=60 or {(r["id"],r["length"]) for r in cases}
            != {(q,l) for q in short for l in ("medium","long")}
            or any(r["question"]!=short[r["id"]]["question"] or r["layouts"]!=short[r["id"]]["layouts"] for r in cases)):
        p.error("Input cohort differs from the original pilot")
    settings=dict(inputs_sha256=digest(args.cases),plan_log_sha256=digest(handoff),
                  code_sha256=digest(Path(__file__)),gemma_tok_sha256=digest(args.gemma_tokenizer),
                  qwen_tok_sha256=QWEN_TOKENIZER_SHA, dependencies={f:digest(ROOT/f) for f in
                  ("run_qa_handoff.py","run_qa_reread.py","run_qa.py","run_wide.py")})
    runs=[(r,m,k) for r in cases for m in (GEMMA,QWEN) for k in ("reread","handoff")]
    random.Random(2823).shuffle(runs)
    auth=os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("Credential input ready: ")
    clients={m:HandoffChat(m,auth,t,args.jobs) for m,t in [(GEMMA,args.gemma_tokenizer),(QWEN,args.qwen_tokenizer)]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with args.output.with_suffix(".jsonl.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            done=resume_log(args.output,settings,args.resume,key=lambda r:(r["id"],r["length"],r["model"],r["condition"]))
            pending=[(r,m,k) for r,m,k in runs if (r["id"],r["length"],m,k) not in done]
            with args.output.open("a",encoding="utf-8") as dst,ThreadPoolExecutor(args.jobs) as pool:
                for i in range(0,len(pending),args.jobs):
                    batch=pending[i:i+args.jobs]
                    futures=[pool.submit(evaluate,r,m,k,plans[r["id"],m],clients[m]) for r,m,k in batch]
                    errors=[]
                    for future in as_completed(futures):
                        try:
                            row=future.result()
                        except Exception as exc:
                            errors.append(exc)
                            continue
                        dst.write(json.dumps({**settings,**row},ensure_ascii=False)+"\n")
                        dst.flush()
                    print(f"{len(done)+i+len(batch)} of {len(runs)} evaluations processed",flush=True)
                    if errors:raise errors[0]
    finally:
        for chat in clients.values():
            chat.pool.shutdown()
            chat.fetchers.shutdown()


if __name__=="__main__":
    main()
