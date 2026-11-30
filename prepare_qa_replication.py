"""Select new MuSiQue questions and expand them with the previous pilot's article builder."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import tempfile

from tokenizers import Tokenizer

from prepare_qa import layout, load_source, musique_case, words
from prepare_qa_length import build, fetch
from run_qa_handoff import GEMMA, QWEN, HandoffChat, PILOT, ROOT
from run_qa_window import WINDOW, document_request

N = 60
SELECTION_SEED = 79307


def select(cache, selection_seed=SELECTION_SEED, exclude=()):
    pilot = [r for r in map(json.loads, (PILOT/"cases.jsonl").open()) if r["dataset"]=="musique"]
    for path in exclude:
        with gzip.open(path, "rt") as source:
            pilot.extend(map(json.loads, source))
    seen_text = {words(r["question"]) for r in pilot}
    seen_hops = {hop for r in pilot for hop in r["id"].split("__")[1].split("_")}
    candidates = []
    for row in load_source(cache,"musique"):
        item = musique_case(row)
        if item and len(item["docs"])==20:
            candidates.append(item)
    candidates.sort(key=lambda r:r["id"])
    random.Random(selection_seed).shuffle(candidates)
    sample = []
    for item in candidates:
        question = words(item["question"])
        hops = set(item["id"].split("__")[1].split("_"))
        if question in seen_text or hops & seen_hops:
            continue
        seen_text.add(question)
        seen_hops.update(hops)
        sample.append(layout(dict(**item,dataset="musique"),2823))
        if len(sample)==N+4:
            return sample
    raise ValueError("Too few distinct two-hop questions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--wiki-cache",type=Path,required=True)
    p.add_argument("--gemma-tokenizer",type=Path,required=True)
    p.add_argument("--qwen-tokenizer",type=Path,required=True)
    p.add_argument("--dir",type=Path,default=ROOT/"results"/"qa_replication")
    p.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    p.add_argument("--exclude", action="append", type=Path, default=[], help="Previously evaluated frozen MuSiQue corpus")
    args = p.parse_args()
    sample = select(args.cache, args.selection_seed, args.exclude)
    custom_sample = bool(args.exclude or args.selection_seed != SELECTION_SEED)
    args.dir.mkdir(exist_ok=True,parents=True)
    paths = (args.gemma_tokenizer,args.qwen_tokenizer)
    encoders = [Tokenizer.from_file(str(t)) for t in paths]
    clients = [HandoffChat(m,"",t,1) for m,t in zip((GEMMA,QWEN),paths)]
    picked, excluded, manifest = [],[],{}
    with tempfile.TemporaryDirectory(dir=args.dir) as tmp:
        tmp = Path(tmp)
        for label, group, cache in (("main",sample[:N],args.wiki_cache),
                                   ("reserve",sample[N:],args.wiki_cache/"reserve")):
            if len(picked)==N:
                break
            titles = sorted({d["title"] for q in group for d in q["documents"].values()})
            if custom_sample:
                cache = cache / hashlib.sha256(json.dumps(titles).encode()).hexdigest()[:16]
            sources = fetch(titles,cache)
            rows = build(group,sources,encoders,tmp/label)
            manifest.update(json.loads((tmp/label/"wiki_revisions.json").read_text()))
            for original,case in zip(group,[r for r in rows if r["length"]=="long"]):
                assert original["id"]==case["id"]
                for key,doc in original["documents"].items():
                    assert doc["text"] in case["documents"][key]["text"]
                full = document_request(case,list(case["documents"]))["messages"]
                halves = [document_request(case, group)["messages"] for group in case["layouts"]["split"]]
                if (min(chat.count(full) for chat in clients) <= WINDOW or
                        (custom_sample and any(chat.count(half) + 768 + 128 + 64 >= WINDOW
                                               for chat in clients for half in halves))):
                    excluded.append(case["id"])
                    continue
                picked.append(case)
                if len(picked)==N:
                    break
        assert len(picked)==N
        with (tmp/"long.gz").open("xb") as dest, gzip.GzipFile(filename="",fileobj=dest,mode="wb",mtime=0) as data:
            for case in picked:
                data.write((json.dumps(case,ensure_ascii=False)+"\n").encode())
        (tmp/"long.gz").replace(args.dir/"cases.jsonl.gz")
    used = sorted({d["title"] for c in picked for d in c["documents"].values()})
    (args.dir/"wiki_revisions.json").write_text(json.dumps({t:manifest[t] for t in used},ensure_ascii=False,indent=2)+"\n")
    print(f"Selected {len(picked)} questions; excluded by token-window checks: {excluded}")
    for chat in clients:
        chat.pool.shutdown()
        chat.fetchers.shutdown()


if __name__=="__main__":
    main()
