"""Check the Gemma result with 768 tokens for notes and reader reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path

from run_qa import steps
from run_qa_budget import LIMITS, Team
from run_qa_handoff import GEMMA, HandoffChat, SEED, digest
from run_qa_window import DEST, NOTES, TOTAL, USE_NOTES, WINDOW, document_request, read_cases
from run_wide import run_problem

NOTE_LIMIT = 768


class ExpandedNotes:
    def __init__(self, chat, original):
        self.chat = chat
        self.original = original
        self.calls = []
        self.spent = 0

    def generate(self, requests):
        return [self.call(req) for req in requests]

    def call(self, req):
        stage, messages = req["stage"], req["messages"]
        size = self.chat.count(messages)
        limit = NOTE_LIMIT if stage.startswith("reader_") else LIMITS[stage]
        allowance = min(limit,WINDOW-size,TOTAL-self.spent-size)
        if allowance <= 0:
            raise ValueError(f"Insufficient room for {stage}")
        def signature(out):
            payload = json.dumps([messages,req["seed"],out],ensure_ascii=False)
            return hashlib.sha256(payload.encode()).hexdigest()
        key = signature(allowance)
        if key in self.original:
            reply = self.original[key]
        else:
            reply = self.chat.call({**req, "cap":size+allowance})
        assert reply["input_tokens"]==size and reply["max_tokens"]==allowance
        assert reply["total_tokens"]==size+reply["output_tokens"]<=WINDOW
        self.spent += reply["total_tokens"]
        assert self.spent<=TOTAL
        self.calls.append({**reply, "stage":stage,"request_hash":key,"replayed":key in self.original})
        return reply


def evaluate(case, base_path, chat):
    base = json.loads(base_path.read_text())
    originals = {c["request_hash"]:c for k in ("sequential","split") for c in base["calls"][k]}
    seq = ExpandedNotes(chat,originals)
    team = ExpandedNotes(chat,originals)
    first,second = base["source_ids"],base["target_ids"]
    source = case["layouts"]["split"].index(first)
    note = document_request(case,first,"reader_"+str(source),NOTES,seed=SEED+source+1)
    # Verify that the first prompt and seed match the primary trial at its original limit.
    payload = json.dumps([note["messages"],note["seed"],384],ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest()==base["calls"]["sequential"][0]["request_hash"]
    notes = seq.call(note)["final_text"]
    prefix = f"{USE_NOTES}\n\nYour notes:\n{notes}\n\nSecond batch:\n"
    seq.call(document_request(case,second,prefix=prefix))
    run_problem(steps(case,"planned_split",TOTAL,SEED),Team(case,team))
    return dict(id=case["id"],model=GEMMA,window=WINDOW,total_budget=TOTAL,note_limit=NOTE_LIMIT,
                base_sha256=digest(base_path),code_sha256=digest(Path(__file__)),
                calls=dict(sequential=seq.calls,split=team.calls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-tokenizer",type=Path,required=True)
    parser.add_argument("--dir",type=Path,default=DEST)
    parser.add_argument("--jobs",type=int,default=8)
    args = parser.parse_args()
    dest = args.dir/"notes768"
    dest.mkdir(exist_ok=True)
    fd = os.open(dest,os.O_RDONLY)
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    tokenizer_hash = digest(args.gemma_tokenizer)
    pending = []
    for case in read_cases():
        base = args.dir/"runs"/(GEMMA.split("/")[1]+"--"+case["id"]+".json")
        assert json.loads(base.read_text())["tokenizers"][0]==tokenizer_hash
        path = dest/base.name
        if path.exists():
            row = json.loads(path.read_text())
            assert row["base_sha256"]==digest(base) and row["code_sha256"]==digest(Path(__file__))
        else:
            pending.append((case,base,path))
    if not pending:
        return
    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    chat = HandoffChat(GEMMA,key,args.gemma_tokenizer,args.jobs)
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            todo = {pool.submit(evaluate,c,b,chat):p for c,b,p in pending}
            for i,future in enumerate(as_completed(todo),1):
                row = future.result()
                path = todo[future]
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(row,ensure_ascii=False)+"\n")
                tmp.replace(path)
                if i%10==0 or i==len(todo):
                    print(f"{30-len(todo)+i}/30 Gemma pairs complete",flush=True)
    finally:
        chat.pool.shutdown()
        chat.fetchers.shutdown()
        os.close(fd)


if __name__=="__main__":
    main()
