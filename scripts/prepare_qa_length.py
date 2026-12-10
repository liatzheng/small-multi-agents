"""Extend MuSiQue passages with prose from the same Wikipedia articles."""
import argparse
from collections import deque
import gzip
import html
import json
from pathlib import Path
import random
import re

import mwparserfromhell
from tokenizers import Tokenizer

import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

def fetch(titles, cache_dir):
    cache_dir.mkdir(exist_ok=True, parents=True)
    sources = {}
    for i in range(0, len(titles), 25):
        group = titles[i:i+25]
        cache = cache_dir / f"batch-{i:03}.json"
        if cache.exists():
            reply = json.loads(cache.read_text())
        else:
            params = dict(action="query", titles="|".join(group), prop="revisions", rvprop="ids|timestamp|content",
                          rvslots="main", redirects=1, format="json", formatversion=2)
            req = Request("https://en.wikipedia.org/w/api.php?" + urlencode(params),
                          headers={"User-Agent":"CS2823-Length-Pilot/1.0 (https://github.com/liatzheng/small-multi-agents)"})
            for attempt in range(4):
                try:
                    with urlopen(req,timeout=75) as res: reply=json.load(res)
                    if "query" not in reply: raise ValueError(str(reply)[:300])
                    break
                except (HTTPError,URLError,TimeoutError) as exc:
                    if attempt==3: raise
                    time.sleep(2**(attempt+1))
            cache.write_text(json.dumps(reply,ensure_ascii=False))
        q=reply["query"]
        aliases={a["from"]:a["to"] for field in ("normalized","redirects") for a in q.get(field,[])}
        by_title={p["title"]:p for p in q["pages"]}
        for name in group:
            title=name
            for _ in range(8):
                if title not in aliases: break
                title=aliases[title]
            page=by_title.get(title,{})
            rev=(page.get("revisions") or [{}])[0]
            sources[name]=dict(title=title, revision=rev.get("revid"), timestamp=rev.get("timestamp"),
                               text=rev.get("slots",{}).get("main",{}).get("content",""))
        print(f"Fetched {min(i+25,len(titles))}/{len(titles)} titles",flush=True)
    return sources


# Sizes apply to each 10-document half; a full case has two halves.
LENGTHS = (("medium", 3000), ("long", 6000))


def prose_lines(wiki):
    wiki = re.sub(r"<!--.*?-->|<ref\b[^<>]*/\s*>|<ref\b[^>]*>.*?</ref\s*>", "", wiki,
                  flags=re.I | re.S)
    paras = []
    for raw in wiki.splitlines():
        s = raw.strip()
        if re.match(r"^=+\s*(references|bibliography|external links|see also|further reading)\s*=+",s,re.I):
            break
        if len(s) < 60 or not re.match(r"^(?:[\w‘“\"']|\[\[(?!File:|Image:|Category:))",s,re.I):
            continue
        clean = mwparserfromhell.parse(s).strip_code(normalize=True,collapse=True)
        clean = " ".join(html.unescape(clean).split())
        if (len(clean.split()) < 10 or not re.search(r"[.!?][\"”’']?$",clean)
                or any(x in clean for x in ("{|","|-","||","{{","}}"))):
            continue
        paras.append(clean)
        if len(paras) >= 90:
            break
    return paras


def shingles(text):
    w=re.findall(r"[\w]+",text.casefold())
    return set(zip(w,w[1:],w[2:]))


def nearby(paragraph, article, rng):
    """Keep frozen benchmark text; draw distinct sentences outward from its likely location."""
    orig=shingles(paragraph)
    if not article: return []
    similarities=[len(orig & p) / max(1,min(len(orig),len(p))) for _,p in article]
    anchor=max(range(len(article)), key=similarities.__getitem__)
    found=similarities[anchor]>=0.23
    if not found: anchor=rng.randrange(len(article)+1)
    left=[]; right=[]
    for i,(p,keys) in enumerate(article):
        if found and i==anchor: continue
        for j,s in enumerate(re.split(r'(?<=[.!?])\s+(?=[A-Z\u201c"])',p)):
            if len(s.split()) < 5: continue
            k=shingles(s)
            if not k or len(k & orig)/len(k) >= 0.48: continue
            if i<anchor: left.append(s)
            else: right.append(s)
    left.reverse()
    l,r=deque(left),deque(right)
    side=rng.choice([True,False])
    choices=[]
    while l or r:
        take_left=(side and l) or not r
        choices.append(("before",l.popleft()) if take_left else ("after",r.popleft()))
        side=not side
    return choices


def build(cases, sources, tokenizers, dest):
    titles={d["title"] for c in cases for d in c["documents"].values()}
    articles={t:[(p,shingles(p)) for p in prose_lines(sources[t]["text"])] for t in sorted(titles)}
    def count(s):
        return max(len(t.encode(s,add_special_tokens=False).ids) for t in tokenizers)
    rows=[]
    for case in cases:
        additions={}; before={}; after={}; used={}
        for k,d in case["documents"].items():
            rng=random.Random(case["id"]+"|"+k)
            additions[k]=deque(nearby(d["text"],articles[d["title"]],rng))
            before[k]=deque();after[k]=[]
            used[k]=count("["+k+"] "+d["title"]+"\n"+d["text"]+"\n\n")
        for name,shard_target in LENGTHS:
            for group in case["layouts"]["split"]:
                while sum(used[k] for k in group)<shard_target:
                    available=[k for k in group if additions[k]]
                    if not available: break
                    k=min(available,key=used.__getitem__)
                    side,s=additions[k].popleft()
                    if count(s)>230: continue
                    if side=="before": before[k].appendleft(s)
                    else: after[k].append(s)
                    used[k]+=count(" "+s)
            docs={}
            for k,d in case["documents"].items():
                text="\n\n".join(x for x in (" ".join(before[k]),d["text"]," ".join(after[k])) if x)
                docs[k]={**d,"text":text}
            rows.append({**case,"length":name,"documents":docs})
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"cases.jsonl.gz").open("xb") as target, gzip.GzipFile(fileobj=target,mode="wb",mtime=0) as f:
        for row in rows: f.write((json.dumps(row,ensure_ascii=False)+"\n").encode())
    manifest={t:{k:v for k,v in sources[t].items() if k!="text"} for t in sorted(titles)}
    (dest/"wiki_revisions.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--wiki-cache",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--gemma-tokenizer",type=Path,required=True)
    p.add_argument("--qwen-tokenizer",type=Path,required=True)
    a=p.parse_args()
    cases=[r for r in map(json.loads,a.cases.open()) if r["dataset"]=="musique"]
    names=sorted({d["title"] for r in cases for d in r["documents"].values()})
    sources=fetch(names,a.wiki_cache)
    build(cases,sources,[Tokenizer.from_file(str(p)) for p in (a.gemma_tokenizer,a.qwen_tokenizer)],a.out_dir)


if __name__=="__main__":
    main()
