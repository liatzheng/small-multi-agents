"""Prepare a reproducible two-hop QA pilot from the public validation splits."""
import argparse
import hashlib
import json
import random
import re
import tempfile
import unicodedata
import urllib.request
from pathlib import Path
from shutil import copyfileobj

SOURCES = {
    "musique": ("musique.jsonl",
                "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/"
                "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl",
                "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"),
    "hotpot": ("hotpot.parquet",
               "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
               "1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
               "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
}


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text, re.UNICODE))


def mentions(text, phrase):
    phrase = words(phrase)
    return bool(phrase) and f" {phrase} " in f" {words(text)} "


def load_source(cache, dataset):
    name, url, expected = SOURCES[dataset]
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=90) as src, temp.open("wb") as dst:
                copyfileobj(src, dst)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected download digest for {name}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected data in {path}")
    if dataset == "musique":
        with path.open(encoding="utf-8") as src:
            return [json.loads(line) for line in src]
    import pyarrow.parquet as parquet
    return parquet.read_table(path).to_pylist()


def record(row, docs, source, target, bridge, source_hint, target_hint):
    question = row["question"]
    answers = [row["answer"], *row.get("answer_aliases", [])]
    # Require a measurable bridge, distinct from the final answer and absent from the question.
    if (source == target or not words(bridge) or mentions(question, bridge)
            or any(words(bridge) == words(a) for a in answers)
            or not mentions(" ".join(docs[source]), bridge)):
        return None
    return dict(id=row["id"], question=question, answers=answers, bridge=bridge, docs=docs,
                source=source, target=target, source_hint=source_hint, target_hint=target_hint)


def musique_case(row):
    steps = row["question_decomposition"]
    if not row["answerable"] or len(steps) != 2 or "#1" not in steps[1]["question"]:
        return None
    first, second = steps
    paras = row["paragraphs"]
    idx = {p["idx"]: i for i, p in enumerate(paras)}
    docs = [(p["title"], p["paragraph_text"]) for p in paras]
    return record(row, docs, idx[first["paragraph_support_idx"]], idx[second["paragraph_support_idx"]],
                  first["answer"], first["question"], second["question"].replace("#1", "the intermediate entity"))


def hotpot_case(row):
    if row["type"] != "bridge":
        return None
    context = row["context"]
    facts = row["supporting_facts"]
    titles = context["title"]
    support = sorted(set(facts["title"]))
    if len(support) != 2 or len(set(titles)) != len(titles):
        return None
    gold = {title: [context["sentences"][titles.index(title)][i]
                    for t, i in zip(facts["title"], facts["sent_id"])
                    if t == title and 0 <= i < len(context["sentences"][titles.index(title)])]
            for title in support}
    links = []
    for a, b in (support, support[::-1]):
        bridge = re.sub(r"\s+\([^()]*\)$", "", b).strip()
        if mentions(" ".join(gold[a]), bridge) and mentions(" ".join([b, *gold[b]]), row["answer"]):
            links.append((a, b, bridge))
    if len(links) != 1:
        return None
    a, b, bridge = links[0]
    docs = [(title, " ".join(sentences)) for title, sentences in zip(titles, context["sentences"])]
    return record(row, docs, titles.index(a), titles.index(b), bridge,
                  "Which named subject connects this passage to the question?",
                  "What fact about this passage's subject completes the answer?")


def layout(case, seed):
    # Opaque IDs are independent of gold roles. Keep the first clue fixed in both layouts.
    rng = random.Random(f"{seed}|{case['dataset']}|{case['id']}")
    docs = case.pop("docs")
    order = list(range(len(docs)))
    rng.shuffle(order)
    ids = {old: f"D{new + 1:02d}" for new, old in enumerate(order)}
    case["documents"] = {ids[i]: {"title": docs[i][0], "text": docs[i][1]} for i in order}
    source, target = (case.pop(field) for field in ("source", "target"))
    case["support"] = [ids[source], ids[target]]
    distractors = [i for i in order if i not in (source, target)]
    rng.shuffle(distractors)
    n = len(order) // 2
    same = [[source, target, *distractors[:n-2]], distractors[n-2:]]
    for group in same:
        rng.shuffle(group)
    split = [g.copy() for g in same]
    # Swap with the most similar-length distractor in the other shard to limit load changes.
    swap = min(split[1], key=lambda i: abs(len(docs[i][1]) - len(docs[target][1])))
    split[0][split[0].index(target)] = swap
    split[1][split[1].index(swap)] = target
    flip = rng.choice([True, False])
    case["layouts"] = {k: [[ids[i] for i in g] for g in (groups[::-1] if flip else groups)]
                       for k, groups in [("same", same), ("split", split)]}
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-dataset", type=int, default=30)
    p.add_argument("--seed", type=int, default=2823)
    args = p.parse_args()
    if args.per_dataset < 1:
        p.error("--per-dataset must be positive")
    selected = []
    for name, convert in [("musique", musique_case), ("hotpot", hotpot_case)]:
        eligible = []
        for row in load_source(args.cache, name):
            case = convert(row)
            if case:
                case["dataset"] = name
                eligible.append(case)
        rng = random.Random(f"{args.seed}|{name}")
        cohort = rng.sample(sorted(eligible, key=lambda r: r["id"]), args.per_dataset)
        selected.extend(layout(case, args.seed) for case in cohort)
        print(f"{name}: {len(cohort)} sampled from {len(eligible)} eligible questions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for case in selected:
            out.write(json.dumps(case, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
