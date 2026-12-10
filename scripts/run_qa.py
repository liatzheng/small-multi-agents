"""Evaluate written evidence handoffs on the prepared MuSiQue and HotpotQA pilot."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import string
from statistics import mean

from prepare_qa import mentions
from run_wide import OpenRouterChat, SAMPLING, resume_log, run_problem, tokenizer_file

CONDITIONS = ("single", "planned_same", "guided_same", "planned_split", "guided_split",
              "closed_book", "first_only", "second_only")
PLAN = ("Two readers will work in parallel on separate sets of passages. You see the question. "
        "Write a short instruction for both readers specifying what facts they should send to "
        "the final answerer. Only write the instruction.")
WORK = ("Work from your supplied passages and follow the leader's instruction. Send a concise "
        "factual report to the final answerer, citing passage IDs beside the facts. "
        "If you lack relevant evidence, say so.")
ANSWER = ("Answer the question as a short span. Cite the IDs of the passages supporting the answer. "
          "Finish with two lines, 'Answer: <short answer>' and 'Evidence: <IDs>'. "
          "If there is no supplied evidence, leave the Evidence line empty.")
GUIDE = ("In {first}, find the intermediate clue for this question: {source_hint}. "
         "State the clue and its relationship to the question. In {second}, find the fact "
         "needed for this question: {target_hint}. State whom or what the fact is about. "
         "Report the evidence from whichever of these passages you have.")


def normalize(text):
    # SQuAD/Hotpot convention: remove English articles and ASCII punctuation.
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_score(prediction, answers):
    pred = normalize(prediction)
    best = 0.0
    for answer in answers:
        gold = normalize(answer)
        if pred and pred == gold:
            return 1, 1.0
        if not pred or pred in {"yes", "no", "noanswer"} or gold in {"yes", "no", "noanswer"}:
            continue
        common = sum((Counter(pred.split()) & Counter(gold.split())).values())
        if common:
            best = max(best, 2 * common / (len(pred.split()) + len(gold.split())))
    return 0, best


def parse(text):
    lines = [line.strip().replace("**", "").strip("` ") for line in text.splitlines()]
    answer = evidence = None
    for line in lines:
        if line.lower().startswith("answer:"):
            answer = line.split(":", 1)[1].strip()
        if line.lower().startswith("evidence:"):
            evidence = re.findall(r"\bD\d+\b", line.upper())
    return answer or "", sorted(set(evidence or [])), bool(answer) and evidence is not None


def passages(case, ids):
    return "\n\n".join(f"[{i}] {case['documents'][i]['title']}\n{case['documents'][i]['text']}"
                       for i in ids)


def steps(case, condition, budget, seed):
    question = f"Question: {case['question']}"
    first, second = case["support"]
    calls = []
    bridge_seen = source_cited = bridge_in_plan = None

    def ask(stage, system, user, cap, offset):
        return {"stage": stage, "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}],
                "cap": cap, "seed": seed + offset}

    def save(round_requests, replies):
        for req, reply in zip(round_requests, replies):
            calls.append({"stage": req["stage"], **reply})

    if condition.startswith(("planned_", "guided_")):
        system, layout = condition.split("_")
        groups = case["layouts"][layout]
        if system == "planned":
            requests = [ask("plan", PLAN, question, budget // 8, 0)]
            replies = yield requests
            save(requests, replies)
            instruction = replies[0]["final_text"]
        else:
            instruction = GUIDE.format(first=first, second=second, source_hint=case["source_hint"],
                                       target_hint=case["target_hint"])
        bridge_in_plan = mentions(instruction, case["bridge"])
        # Same worker/merger caps in both conditions; the oracle's planning allowance goes unused.
        requests = [ask(f"reader_{i}", WORK, f"{question}\nInstruction: {instruction}\n\n"
                        + passages(case, group), budget // 4, i + 1) for i, group in enumerate(groups)]
        replies = yield requests
        save(requests, replies)
        source_report = next(r["final_text"] for r, group in zip(replies, groups) if first in group)
        bridge_seen = mentions(source_report, case["bridge"])
        source_cited = bool(re.search(rf"\b{first}\b", source_report, re.I))
        reports = "\n\n".join(f"Reader {i+1}: {r['final_text']}" for i, r in enumerate(replies))
        user, cap = f"{question}\n\nReader reports:\n{reports}", budget - budget // 8 - 2*(budget // 4)
    else:
        ids = {"single": list(case["documents"]), "closed_book": [],
               "first_only": [first], "second_only": [second]}[condition]
        user, cap = f"{question}\n\n{passages(case, ids)}", budget
        instruction = None
    requests = [ask("answer", ANSWER, user, cap, 3)]
    replies = yield requests
    save(requests, replies)
    prediction, cited, parsed = parse(replies[0]["final_text"])
    em, f1 = answer_score(prediction, case["answers"])
    overlap = len(set(cited).intersection(case["support"]))
    return dict(dataset=case["dataset"], id=case["id"], condition=condition, instruction=instruction,
                calls=calls, prediction=prediction, answer_em=em, answer_f1=f1, cited=cited,
                evidence_f1=2*overlap / (len(cited)+2), both_cited=set(cited)==set(case["support"]),
                parsed=parsed, bridge_in_source_report=bridge_seen, source_passage_cited=source_cited,
                bridge_in_plan=bridge_in_plan, total_tokens=sum(c["total_tokens"] for c in calls),
                truncated=any(c["stop_reason"] != "stop" for c in calls))


def describe(rows):
    cells = defaultdict(list)
    indexed = {}
    for row in rows:
        cells[row["dataset"], row["condition"]].append(row)
        indexed[row["dataset"], row["id"], row["condition"]] = row
    for (dataset, condition), group in sorted(cells.items()):
        bridge = [r["bridge_in_source_report"] for r in group if r["bridge_in_source_report"] is not None]
        clue = f"{mean(bridge):.3f}" if bridge else "n/a"
        print(f"{dataset:8} {condition:15} n={len(group):3}  EM={mean(r['answer_em'] for r in group):.3f}"
              f"  F1={mean(r['answer_f1'] for r in group):.3f}  bridge={clue}"
              f"  evidenceF1={mean(r['evidence_f1'] for r in group):.3f}"
              f"  tokens={mean(r['total_tokens'] for r in group):.0f}"
              f"  sequential_output={mean(r['critical_output_tokens'] for r in group):.0f}"
              f"  incomplete={sum(not r['parsed'] or r['truncated'] for r in group)}")
    for dataset in sorted({r["dataset"] for r in rows}):
        for layout in ("same", "split"):
            pairs = []
            screened = []
            for r in cells[dataset, "planned_" + layout]:
                key = dataset, r["id"]
                guided = indexed.get((*key, "guided_" + layout))
                if guided:
                    diff = guided["answer_em"] - r["answer_em"]
                    pairs.append(diff)
                    controls = [indexed.get((*key, c)) for c in ("closed_book", "first_only", "second_only")]
                    if all(c and c["answer_em"] == 0 for c in controls):
                        screened.append(diff)
            if pairs:
                print(f"{dataset} {layout}: paired guided minus planned EM {mean(pairs):+.3f} (n={len(pairs)})")
            if screened:
                print(f"  among questions missed by all three shortcut controls: "
                      f"{mean(screened):+.3f} (n={len(screened)})")
        for system in ("planned", "guided"):
            differences = []
            for r in cells[dataset, system + "_same"]:
                split = indexed.get((dataset, r["id"], system + "_split"))
                if split:
                    differences.append(split["answer_em"] - r["answer_em"])
            if differences:
                print(f"{dataset} {system}: paired split minus same EM "
                      f"{mean(differences):+.3f} (n={len(differences)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--dataset", choices=["musique", "hotpot"])
    parser.add_argument("--limit", type=int, help="maximum questions per dataset")
    parser.add_argument("--budget", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1, help="maximum evaluations running concurrently")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary", action="store_true", help="summarize an existing log without inference")
    parser.add_argument("--tokenizer", type=Path, help="existing Gemma 3 tokenizer.json")
    args = parser.parse_args()
    if args.summary:
        with args.output.open() as src:
            describe([json.loads(line) for line in src])
        return
    if args.budget < 8 or args.limit is not None and args.limit < 1:
        parser.error("budget must be at least 8 and limit must be positive")
    if args.jobs < 1:
        parser.error("jobs must be positive")
    model, provider = "google/gemma-3-12b-it", "deepinfra/bf16"
    cases_bytes = args.cases.read_bytes()
    cases = [json.loads(line) for line in cases_bytes.splitlines()]
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY in the run environment")
    settings = dict(model=model, provider=provider, budget=args.budget, sampling=SAMPLING,
                    seed=args.seed, cases_sha256=hashlib.sha256(cases_bytes).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chat = OpenRouterChat(model, provider, key, args.tokenizer or tokenizer_file(), 2 * args.jobs)
    try:
        with args.output.with_name(args.output.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finished = resume_log(args.output, settings, args.resume, key=lambda r: (r["dataset"], r["id"], r["condition"]))
            counts = Counter()
            tasks = []
            for case in cases:
                dataset = case["dataset"]
                if (args.dataset and args.dataset != dataset) or (args.limit and counts[dataset] >= args.limit):
                    continue
                counts[dataset] += 1
                for cond in dict.fromkeys(args.conditions):
                    if (dataset, case["id"], cond) not in finished:
                        tasks.append((case, cond))
            with args.output.open("a", encoding="utf-8") as dst, ThreadPoolExecutor(args.jobs) as pool:
                for offset in range(0, len(tasks), args.jobs):
                    batch = tasks[offset:offset + args.jobs]
                    futures = [pool.submit(run_problem, steps(case, cond, args.budget, args.seed), chat)
                               for case, cond in batch]
                    error = None
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                        except Exception as exc:
                            error = exc
                            continue
                        dst.write(json.dumps({**settings, **result}, ensure_ascii=False) + "\n")
                        dst.flush()
                    if error is not None:
                        raise error
                    print(f"{offset + len(batch)}/{len(tasks)} new evaluations saved", flush=True)
    finally:
        chat.pool.shutdown()
        chat.fetchers.shutdown()
    with args.output.open() as src:
        describe([json.loads(line) for line in src])


if __name__ == "__main__":
    main()
