"""Offline checks for routing, the two evidence layouts and the pilot's scoring rules."""
import json
from pathlib import Path
import unittest

from prepare_qa import mentions
from run_qa import CONDITIONS, answer_score, parse, steps

CASES = Path(__file__).parent / "results" / "qa_pilot" / "cases.jsonl"


class PilotChecks(unittest.TestCase):
    def test_scoring(self):
        self.assertEqual(answer_score("The U.S.", ["US"]), (1, 1))
        self.assertEqual(answer_score("red car", ["blue car"]), (0, 0.5))
        self.assertEqual(answer_score("no", ["no country"]), (0, 0))
        self.assertEqual(answer_score("", ["answer"]), (0, 0))
        self.assertEqual(parse("**Answer:** Kai\nEvidence: D02, D02"), ("Kai", ["D02"], True))
        self.assertFalse(parse("Maybe Kai")[2])
        self.assertFalse(mentions("acornsoftness", "Acornsoft"))

    def test_cohort_and_routes(self):
        rows = [json.loads(line) for line in CASES.read_text().splitlines()]
        for name in ("musique", "hotpot"):
            self.assertEqual(len({r["id"] for r in rows if r["dataset"] == name}), 30)
        for row in rows:
            source, target = row["support"]
            ids = set(row["documents"])
            groups = row["layouts"]
            for layout, pair in groups.items():
                self.assertCountEqual(pair[0] + pair[1], ids)
                self.assertEqual(len(pair[0]), len(pair[1]))
                self.assertEqual(any(source in g and target in g for g in pair), layout == "same")
            for a, b in zip(groups["same"], groups["split"]):
                self.assertEqual(source in a, source in b)
                self.assertEqual(len(set(a) ^ set(b)), 2)
            for cond in CONDITIONS:
                with self.subTest(case=row["id"], cond=cond):
                    self.check_route(row, cond)

    def check_route(self, row, cond):
        source, target = row["support"]
        source_index = None
        if "_" in cond and cond.rsplit("_", 1)[-1] in row["layouts"]:
            groups = row["layouts"][cond.split("_")[-1]]
            source_index = next(i for i, g in enumerate(groups) if source in g)
        flow = steps(row, cond, 32000, 42)
        replies, total_cap = None, 0
        while True:
            try:
                requests = flow.send(replies)
            except StopIteration as finished:
                result = finished.value
                break
            replies = []
            for req in requests:
                total_cap += req["cap"]
                user = req["messages"][1]["content"]
                if req["stage"] == "plan":
                    self.assertEqual(user, "Question: " + row["question"])
                    reply = "Send the named subject and relevant fact."
                elif req["stage"].startswith("reader_"):
                    i = int(req["stage"][-1])
                    for doc_id, doc in row["documents"].items():
                        self.assertEqual(f"[{doc_id}] {doc['title']}\n" in user, doc_id in groups[i])
                    reply = f"{row['bridge']} [{source}]" if i == source_index else "No report."
                else:
                    if source_index is not None:
                        self.assertIn("Reader reports:", user)
                        self.assertFalse(any(d["text"] in user for d in row["documents"].values()))
                    reply = f"Answer: {row['answers'][0]}\nEvidence: {source} {target}"
                replies.append(dict(final_text=reply, total_tokens=10, stop_reason="stop"))
        self.assertLessEqual(total_cap, 32000)
        self.assertEqual(result["answer_em"], 1)
        self.assertEqual(result["evidence_f1"], 1)
        if source_index is not None:
            self.assertTrue(result["bridge_in_source_report"])
            self.assertFalse(result["bridge_in_plan"])
            if cond.startswith("guided"):
                self.assertFalse(any(mentions(result["instruction"], a) for a in row["answers"]))


if __name__ == "__main__":
    unittest.main()
