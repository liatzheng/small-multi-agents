"""Run the single agent, ensemble, and hierarchies on ledger aggregation problems through OpenRouter."""

import argparse
import ast
import functools
import json
import math
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_ledger import CUSTOMERS
from run_wide import SAMPLING, OpenRouterChat, resume_log, run_problem, tokenizer_file

# Gemma 4B slips when it adds a dozen numbers in one expression, so every role adds stepwise.
# Stated as a general rule, it made workers keep one grand total even when asked to filter or
# group, so it applies only to adding a list.
ADDING = "When you add a list of numbers, add them one at a time, writing each running total."
ANSWER_PROMPT = ("Work through the problem step by step. " + ADDING + " End your response with "
                 "the final answer on its own line in the form {form}")
WORK_PROMPT = (
    "You are a worker on a team. You see one store's ledger and an instruction. Follow the "
    "instruction step by step. " + ADDING + " Then write a line starting with REPORT: "
    "followed by exactly what the instruction asks you to report. Your team sees only what "
    "comes after REPORT:."
)
PLAN_PROMPT = (
    "You are the orchestrator of a team. The data is the sales ledgers of several stores; each "
    "row is customer, category, amount. Each worker will receive one store's ledger and your "
    "instruction, nothing else. A reconstructor will then see the question, your instruction, "
    "and every worker's report, but not the ledgers, and must answer the question from the "
    "reports alone. Write the instruction for the workers: what to compute from their store's "
    "ledger and exactly what to report so that the question can be answered from the reports. "
    "Do not answer the question. Return only the instruction."
)
# A 27B planner wrote long instructions that asked for extra fields and forbade any text but the
# report, so workers stopped adding stepwise and some dropped REPORT:. This asks for the opposite.
BRIEF_PLAN_PROMPT = PLAN_PROMPT[:-len("Return only the instruction.")] + (
    "Keep the instruction short, a few sentences, and ask only for the numbers the "
    "reconstructor needs, nothing more. Workers write out their working and then their report "
    "after REPORT:, so do not tell them to leave out their working or to drop the REPORT: line. "
    "Return only the instruction."
)
REVISE_PROMPT = (
    "You are the orchestrator of a team. The data is the sales ledgers of several stores; each "
    "row is customer, category, amount. You wrote the instruction below for the workers, and "
    "one worker tried it on the ledger below. A reconstructor will see the question, the "
    "instruction, and every worker's report, but not the ledgers, and must answer the question "
    "from the reports alone. Check the worker's working and report against the ledger: is the "
    "report correct, and does it hold what the reconstructor needs? Then write the final "
    "instruction for all workers, fixing anything that went wrong or was unclear. Do not "
    "answer the question. Return only the final instruction."
)
# Code merges schema reports, so the leader writes a protocol rather than prose: fields each
# worker fills, how each combines across stores, and a formula from the combined fields to the
# answer. Combining is limited to sum, min, and max, which code can do without the ledgers.
SCHEMA_PROMPT = (
    "You are the orchestrator of a team. The data is the sales ledgers of several stores; each "
    "row is customer, category, amount. Each worker will receive one store's ledger and your "
    "protocol, nothing else, and report the protocol's fields. Code, not a model, then combines "
    "the reports: it combines each field across all stores as the field says (sum, min, or "
    "max), and computes the answer from the combined fields with your formula. Write the "
    "protocol as JSON with two keys. \"fields\": a list of objects with \"name\" (a short "
    "identifier), \"kind\" (\"number\", or \"per_customer\" for one number per customer), "
    "\"combine\" (\"sum\", \"min\", or \"max\"), and \"compute\" (a complete instruction a worker "
    "can follow with only its ledger: which rows to use and what to add or count). \"answer\": "
    "an arithmetic formula over the field names using only + - * / and parentheses; write no "
    "functions such as sum or floor, because code already combines each field across stores "
    "and rounds the result down to a whole number. If the question asks for one number per "
    "customer, use per_customer fields: the formula is then applied to each customer, with "
    "each per_customer field standing for that customer's combined value. A per_customer field "
    "is one field whose value maps every customer to a number, so do not make one field per "
    "customer. For example, for "
    "the question \"What is the largest single amount across all stores?\" a protocol is "
    "{\"fields\": [{\"name\": \"largest\", \"kind\": \"number\", \"combine\": \"max\", "
    "\"compute\": \"the largest amount of any row in your ledger\"}], \"answer\": \"largest\"}. "
    "Do not answer the question. Return only the JSON."
)
# Questions whose answer is a count of customers or the top customer need a step after the
# per-customer formula, so this protocol adds "reduce". The plain schema prompt stays as run.
_REDUCE = (
    "\"reduce\" says how code turns the formula into the answer: \"each\" when the question "
    "asks for one number per customer, \"count\" when it asks how many customers have some "
    "property (code counts the customers whose formula value is above 0, so the formula is the "
    "condition, such as x > 5, not a count), \"top\" when it asks "
    "which customer has the largest of something (code picks the customer with the largest "
    "formula value), or \"none\" when there are no per_customer fields and the formula gives "
    "the one number asked for. ")
PROTOCOL_PROMPT = SCHEMA_PROMPT.replace("Write the protocol as JSON with two keys.",
                                        "Write the protocol as JSON with three keys.", 1)
PROTOCOL_PROMPT = PROTOCOL_PROMPT.replace(
    "using only + - * / and parentheses;",
    "using only + - * /, the comparisons > >= < <= (worth 1 if true and 0 if false), and "
    "parentheses;", 1)
PROTOCOL_PROMPT = PROTOCOL_PROMPT.replace(
    "If the question asks for one number per customer, use per_customer fields",
    "If the answer depends on each customer's values, use per_customer fields", 1)
PROTOCOL_PROMPT = PROTOCOL_PROMPT.replace("For example, for", _REDUCE + "For example, for", 1)
PROTOCOL_PROMPT = PROTOCOL_PROMPT.replace("\"answer\": \"largest\"}", "\"answer\": \"largest\", "
                                          "\"reduce\": \"none\"}", 1)
PEER_PROMPT = SCHEMA_PROMPT.replace(
    "You are the orchestrator of a team.",
    "You are one of several peers on a team with no leader. Each peer proposes a protocol from "
    "the ledger it sees, and the peers then vote for one.", 1)
PEER_PROTOCOL_PROMPT = PROTOCOL_PROMPT.replace(
    "You are the orchestrator of a team.",
    "You are one of several peers on a team with no leader. Each peer proposes a protocol from "
    "the ledger it sees, and the peers then vote for one.", 1)
VOTE_PROMPT = (
    "You are one of several peers on a team with no leader. The data is the sales ledgers of "
    "several stores; each row is customer, category, amount. The peers proposed the protocols "
    "below. The chosen protocol goes to every worker with one store's ledger, and code then "
    "combines each field across all stores as the field says and computes the answer with the "
    "protocol's formula, rounded down. Check each protocol against the question and the ledger "
    "you see: would it give the right answer? Think it through, then end with a line VOTE: "
    "<number> naming the best protocol."
)
VOTE = re.compile(r"vote[*_\s]*:[*_\s]*#?(\d+)", re.I)
# Three proposers give a majority without paying for one proposal per store at 32 stores.
PEERS = 3
SCHEMA_WORK_PROMPT = (
    "You are a worker on a team. You see one store's ledger and a list of fields to compute "
    "from it. Compute each field step by step. " + ADDING + " Then write a line starting with "
    "REPORT: followed by a JSON object with one key per field name: a number for a number "
    "field, and for a per_customer field an object mapping each customer who appears in your "
    "ledger to their number. Your team sees only what comes after REPORT:."
)
# Schema workers dropped a row about one store in thirteen when they wrote only running totals;
# copying each row first brought 32-store totals level with oracle workers (0.98 against 0.92).
ROWS = ("Go through the ledger one row at a time, in order: for each row, write the row, then the "
        "new running total of each field it changes. ")
SCHEMA_ROW_WORK_PROMPT = SCHEMA_WORK_PROMPT.replace("step by step. ", "step by step. " + ROWS, 1)
ROW_WORK_PROMPT = WORK_PROMPT.replace("step by step. ", "step by step. " + ROWS.replace(
    "of each field it changes", "it changes"), 1)
# Every wording that made workers copy rows hurt filters (category, amount). Asking them to
# check each condition helped filters but, without the adding sentence, workers wrote a REPORT:
# line per running total; with both, 32-store workers were right on 0.99 of csv totals and
# filters and 0.84-0.94 of prose ones (plain: 0.98, 0.52, 0.62, 0.40).
CHECK_ROWS = "For each row, check every condition the instruction names before you use the row."
CHECKED_WORK_PROMPT = WORK_PROMPT.replace(ADDING, ADDING + " " + CHECK_ROWS, 1)
SCHEMA_CHECKED_WORK_PROMPT = SCHEMA_WORK_PROMPT.replace(ADDING, ADDING + " " + CHECK_ROWS, 1)
MIN_SCHEMA_WORK_PROMPT = SCHEMA_WORK_PROMPT.replace(
    "Compute each field step by step. " + ADDING + " ", "Compute each field as it says. ", 1)
RECONSTRUCT_PROMPT = (
    "You are the reconstructor on a team. Each worker followed the instruction below on one "
    "store's ledger and wrote a report. You cannot see the ledgers. Combine the reports to "
    "answer the question, step by step. " + ADDING + " End your response with the final "
    "answer on its own line in the form {form}"
)
MERGE_PROMPT = (
    "You are a merger on a team. Workers each followed the instruction below on one store's "
    "ledger and wrote a report. Each input below is either such a report or a merged report "
    "covering several stores. You cannot see the ledgers. Combine the inputs into one report in "
    "the same format that covers all of their stores, step by step. " + ADDING + " Then write a "
    "line starting with REPORT: followed by the combined report. Your team sees only what comes "
    "after REPORT:."
)
# Minimal prompts: no agent is told how to work, only its role and how to communicate. Every
# other prompt here carries a designer's method (step by step, running totals); with these, how
# workers work is the planner's to decide, and the single agent gets no method either.
_RESPONSIBLE = ("Workers do exactly what your instruction says and nothing more, so the "
                "instruction must say how to work as well as what to report. ")
MIN_ANSWER_PROMPT = ANSWER_PROMPT.replace("Work through the problem step by step. " + ADDING + " ",
                                          "", 1)
MIN_WORK_PROMPT = WORK_PROMPT.replace("instruction step by step. " + ADDING + " ",
                                      "instruction. ", 1)
MIN_RECONSTRUCT_PROMPT = RECONSTRUCT_PROMPT.replace(
    "answer the question, step by step. " + ADDING + " ", "answer the question. ", 1)
MIN_MERGE_PROMPT = MERGE_PROMPT.replace(", step by step. " + ADDING + " ", ". ", 1)
MIN_PLAN_PROMPT = PLAN_PROMPT.replace("Do not answer the question.",
                                      _RESPONSIBLE + "Do not answer the question.", 1)
_RESPONSIBLE_FIELDS = (_RESPONSIBLE.replace("your instruction says", "each compute instruction says")
                       .replace("the instruction must", "each must"))
MIN_PROTOCOL_PROMPT = PROTOCOL_PROMPT.replace(
    "Do not answer the question.", _RESPONSIBLE_FIELDS + "Do not answer the question.", 1)
MIN_PEER_PROTOCOL_PROMPT = PEER_PROTOCOL_PROMPT.replace(
    "Do not answer the question.", _RESPONSIBLE_FIELDS + "Do not answer the question.", 1)
# Structured messages merged by agents, not code: the planner names the fields workers report
# as JSON and tells the mergers in words how to combine them. The kinds are generic data shapes.
JSON_KINDS = {"number": "<number>", "per_customer": '{"<customer>": <number>, ...}',
              "names": '["<customer>", ...]'}
JSON_PLAN_PROMPT = (
    "You are the orchestrator of a team. The data is the sales ledgers of several stores; each "
    "row is customer, category, amount. Each worker will receive one store's ledger and your "
    "protocol, nothing else, and report the protocol's fields as JSON. Mergers will then see the "
    "question, your protocol, and the workers' reports, but not the ledgers, and must combine "
    "the reports to answer the question. Write the protocol as JSON with two keys. \"fields\": "
    "a list of objects with \"name\" (a short identifier), \"kind\" (\"number\", "
    "\"per_customer\" for one number per customer, or \"names\" for a list of customer "
    "names), and \"compute\" (what a worker computes from its ledger). \"merge\": an "
    "instruction for the mergers saying how to combine the reports and get the answer. Workers "
    "and mergers do exactly what your protocol says and nothing more, so it must say how to work "
    "as well as what to report. Do not answer the question. Return only the JSON."
)
MIN_JSON_WORK_PROMPT = (
    "You are a worker on a team. You see one store's ledger and a list of fields to compute from "
    "it. Compute each field as it says. Then write a line starting with REPORT: followed by a "
    "JSON object in the form the instruction shows. Your team sees only what comes after REPORT:."
)
# Generic care: every agent that computes is asked to show its process, with nothing about how
# to do the task. Without it, workers given the correct instruction wrote only the number
# (median 8 output tokens) and were right on 0.51 of store totals.
TRACE = ("Work carefully, and write out your process step by step, showing every calculation, "
         "before you give your result.")
TRACE_ANSWER_PROMPT = TRACE + " " + MIN_ANSWER_PROMPT
TRACE_WORK_PROMPT = MIN_WORK_PROMPT.replace("Follow the instruction. ",
                                            "Follow the instruction. " + TRACE + " ", 1)
TRACE_JSON_WORK_PROMPT = MIN_JSON_WORK_PROMPT.replace("Compute each field as it says. ",
                                                      "Compute each field as it says. " + TRACE + " ", 1)
TRACE_RECONSTRUCT_PROMPT = MIN_RECONSTRUCT_PROMPT.replace(
    "Combine the reports to answer the question. ",
    "Combine the reports to answer the question. " + TRACE + " ", 1)
TRACE_MERGE_PROMPT = MIN_MERGE_PROMPT.replace("covers all of their stores. ",
                                              "covers all of their stores. " + TRACE + " ", 1)
# Generic planning aids for the leader; neither says how to do the task. Backward planning
# asks it to start from how the answer will be computed; rehearsal lets it check its plan on
# two stores, small enough for one agent to work out the right answer itself.
BACKWARD_PLAN_PROMPT = MIN_PLAN_PROMPT.replace(
    "Do not answer the question.",
    "Plan backwards before you write: first work out how the final answer will be computed from "
    "what every store reports, then what each store must report so that nothing the "
    "reconstructor needs is missing, and only then write the instruction. End with the "
    "instruction after a line FINAL INSTRUCTION:. Do not answer the question.", 1).replace(
    "Return only the instruction.", "", 1).strip()
# A general rule for splitting work, not a task method: partial results must combine without
# loss. Leaders asked for per-store averages (rounded) or names without amounts, and middle
# mergers applied the question's final condition to partial sums.
MERGEABLE = ("Ask workers for quantities that can be processed further across stores, such as "
             "sums, counts, or lists, not values that are already divided, rounded, or filtered "
             "by the question's final condition; the reconstructor does that last step once, at "
             "the end. ")
MERGEABLE_PLAN_PROMPT = MIN_PLAN_PROMPT.replace("Do not answer the question.",
                                                MERGEABLE + "Do not answer the question.", 1)
MERGEABLE_MERGE_PROMPT = TRACE_MERGE_PROMPT.replace(
    "Then write a line starting with REPORT:",
    "Keep the combined report in the same form as the inputs, with nothing divided, rounded, or "
    "left out; the question's final step is done only at the end, not by you. Then write a line "
    "starting with REPORT:", 1)
# A general rule about slips, not a task method: the leader still decides how workers work.
# Workers given only "compute the total" added 12 numbers in one line and were off by one in
# over half of stores, while the correct instruction (a running total) was right on 0.997.
STEPS = ("Workers slip when they do a long calculation in one go, so say how they should break "
         "their work into small steps and write down each intermediate result. ")
STEPS_PLAN_PROMPT = MIN_PLAN_PROMPT.replace("Do not answer the question.",
                                            STEPS + "Do not answer the question.", 1)
MERGEABLE_STEPS_PLAN_PROMPT = MERGEABLE_PLAN_PROMPT.replace(
    "Do not answer the question.", STEPS + "Do not answer the question.", 1)
REHEARSE_PROMPT = (
    "You are the orchestrator of a team. The data is the sales ledgers of several stores; each "
    "row is customer, category, amount. You wrote the worker instruction below. As a rehearsal, "
    "two workers followed it on the two ledgers below, and a reconstructor combined their reports "
    "to answer the question for these two stores only. " + TRACE + " Work out the correct answer "
    "for these two stores yourself, and compare it with the reconstructor's answer and with each "
    "worker's report. If anything went wrong, such as a wrong report, something the "
    "reconstructor needed but did not get, or an unclear format, rewrite the instruction to fix "
    "it; otherwise keep it. Workers do exactly what the instruction says and nothing more. End "
    "with the instruction for all workers after a line FINAL INSTRUCTION:."
)
FINAL_INSTRUCTION = re.compile(r"final[*_\s]+instruction[*_\s]*:[*_\s]*", re.I)
PEER_PLAN_PROMPT = MIN_PLAN_PROMPT.replace(
    "You are the orchestrator of a team.",
    "You are one of several peers on a team with no leader. Each peer proposes a worker "
    "instruction from the ledger it sees, and the peers then vote for one.", 1)
PEER_VOTE_PROMPT = (
    "You are one of several peers on a team with no leader. The data is the sales ledgers of "
    "several stores; each row is customer, category, amount. The peers proposed the worker "
    "instructions below. The chosen instruction goes to every worker with one store's ledger, "
    "and mergers then combine the workers' reports, without the ledgers, to answer the question. "
    "Vote for the instruction that would lead to the right answer: end with a line VOTE: <number>."
)
# For linked rows, every worker also reports its store's total in a fixed form, so code can pass
# it to the stores that refer to it. Only this line is not left to the planner.
STORE_TOTAL_LINE = "Also report one line: store total = <the sum of all amounts in your ledger>"
SCHEDULE_PROMPT = (
    "You are the orchestrator of a team. The data is the sales ledgers of several stores; each "
    "row is customer, category, amount. Each worker will receive one store's ledger and your "
    "instruction, nothing else, and will also report its store's total, the sum of all its "
    "amounts. A reconstructor will then see the question, your instruction, and every worker's "
    "report, but not the ledgers, and must answer the question from the reports alone. If a "
    "store's ledger cannot be completed without another store's total, write a line "
    "'Store <a> needs Store <b>'; the worker for store a will then run after store b's worker "
    "and be given its total. Write the instruction for the workers: what to compute from their "
    "store's ledger and exactly what to report so that the question can be answered from the "
    "reports. Then write the needs lines, if any. Do not answer the question. Return only the "
    "instruction and the needs lines."
)
DISCOVER_RULE = (
    " If a row's amount refers to another store's total and you were not given that total, do "
    "not guess: write only a line NEED: Store <number>, naming that store, and no REPORT. You "
    "will be run again with its total."
)
CEO_PLAN_PROMPT = (
    "You lead a company that answers a question about the sales ledgers of several stores; each "
    "row is customer, category, amount. The stores are split into groups. Each group has a "
    "manager and one worker per store. Each manager will receive the question and your "
    "instruction, plan the work for its workers, and send you one group report. You will then "
    "see only the group reports, not the ledgers, and must answer the question from them. Write "
    "the instruction for the managers: exactly what each group report must contain so that the "
    "question can be answered from the group reports. Do not answer the question. Return only "
    "the instruction."
)
MANAGER_PLAN_PROMPT = (
    "You are a manager in a company. Each store in your group goes to its own worker, who "
    "receives the store's ledger and your instruction, nothing else; each row is customer, "
    "category, amount. After the workers report, you will combine their reports, without "
    "seeing the ledgers, into the group report your leader asks for. Write the instruction for "
    "your workers: what to compute from their store's ledger and exactly what to report so that "
    "you can build the group report from their reports. Do not answer the question. Return "
    "only the instruction."
)
MANAGER_MERGE_PROMPT = (
    "You are a manager in a company. Each of your workers followed your instruction below on "
    "one store's ledger and wrote a report. You cannot see the ledgers. Combine the reports "
    "into the group report your leader's instruction asks for, step by step. " + ADDING + " Then "
    "write a line starting with REPORT: followed by the group report. Your leader sees only "
    "what comes after REPORT:."
)
CEO_MERGE_PROMPT = (
    "You lead a company. Each manager followed your instruction below for a group of stores and "
    "sent a group report. You cannot see the ledgers. Combine the group reports to answer the "
    "question, step by step. " + ADDING + " End your response with the final answer on its own "
    "line in the form {form}"
)
# The CEO hierarchy with only role, format, and the trace sentence. Managers write the workers'
# instruction, so they get the planner's reminder that workers do only what it says.
TRACE_MANAGER_PLAN_PROMPT = MANAGER_PLAN_PROMPT.replace(
    "Do not answer the question.", _RESPONSIBLE + "Do not answer the question.", 1)
TRACE_MANAGER_MERGE_PROMPT = MANAGER_MERGE_PROMPT.replace(
    ", step by step. " + ADDING + " ", ". " + TRACE + " ", 1)
TRACE_CEO_MERGE_PROMPT = CEO_MERGE_PROMPT.replace(", step by step. " + ADDING + " ",
                                                  ". " + TRACE + " ", 1)
# The CEO's merge sees one report per group rather than per store, so it holds back less.
CEO_MERGE_SHARE = 8
# A manager's planning call carries its prompt, so it takes a quarter of the group's budget, and
# the same is held back for its merge.
MANAGER_SHARE = 4
SYSTEMS = ("single_agent", "ensemble", "hierarchy_oracle", "hierarchy_reconstruct", "hierarchy",
           "hierarchy_tree_reconstruct", "hierarchy_tree", "hierarchy_schedule",
           "hierarchy_discover", "hierarchy_ceo", "hierarchy_brief", "hierarchy_brief_tree",
           "hierarchy_pilot", "hierarchy_pilot_tree", "hierarchy_schema", "peers_schema",
           "hierarchy_oracle_rows", "hierarchy_tree_rows", "hierarchy_schema_rows",
           "peers_schema_rows", "hierarchy_protocol", "peers_protocol", "protocol_check",
           "protocol_repair", "protocol_vote", "hierarchy_oracle_checked",
           "hierarchy_tree_checked", "protocol_check_checked", "protocol_vote_checked",
           "single_agent_min", "ensemble_min", "hierarchy_oracle_min", "hierarchy_min",
           "hierarchy_tree_min", "protocol_check_min", "peers_protocol_min",
           "hierarchy_reconstruct_min", "hierarchy_tree_reconstruct_min", "hierarchy_json_min",
           "hierarchy_json_tree_min", "peers_tree_min", "single_agent_trace", "ensemble_trace",
           "hierarchy_reconstruct_trace", "hierarchy_tree_reconstruct_trace", "hierarchy_trace",
           "hierarchy_tree_trace", "hierarchy_json_trace", "hierarchy_json_tree_trace",
           "peers_tree_trace", "tree_backward", "tree_rehearse", "tree_backward_rehearse",
           "tree_mergeable", "tree_leader_rule", "hierarchy_tree2_reconstruct_trace",
           "hierarchy_tree2_trace", "hierarchy_ceo_trace", "tree_steps", "tree_mergeable_steps",
           "team_v2", "team_v2_noR", "team_v2_noC", "team_v2_noF", "team_v2_noQ",
           "reconstruct_R")
# The reconstructor's share is held back from the workers so they cannot starve it.
RECONSTRUCT_SHARE = 4
PLAN_SHARE = 8
# A tree merge gives each merger at most this many reports, so no call adds a wide list.
FAN_IN = 4

REPORT_LINE = re.compile(r"^[\W_]*report[\W_]*:[*_\s]*", re.I | re.M)
ANSWER_LINE = re.compile(r"answer[*_\s]*:[*_\s]*(.+)$", re.I | re.M)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
PAIR = re.compile(r"([A-Za-z]+)\**\s*[=:]\s*\**\s*(-?\d+)")
TOTAL = re.compile(r"total\s*=\s*\**\s*(-?\d+)", re.I)
STORE_TOTAL = re.compile(r"store[*_\s]*total\s*=\s*\**\s*(-?\d+)", re.I)
NEEDS_LINE = re.compile(r"^[\W_]*Store\s+(\d+)\s+needs\s+Store\s+(\d+)\W*$", re.I | re.M)
NEED = re.compile(r"^[\W_]*NEED[\W_]*:[*_\s]*Store\s+(\d+)", re.I | re.M)


def customer_values(text):
    """Read 'Name = value' pairs for known customers; a later pair for a name wins."""
    return {name: int(value) for name, value in PAIR.findall(text) if name in CUSTOMERS}


def parse_answer(text, problem):
    """Read the last 'Answer:' as a list aligned with the targets, None where a value is missing."""
    matches = list(ANSWER_LINE.finditer(text))
    if not matches:
        return None, False
    lines = [l for l in text.splitlines() if l.strip()]
    format_ok = bool(ANSWER_LINE.search(lines[-1]))
    if problem["question_type"] == "top_customer":
        names = [w for w in re.findall(r"[A-Za-z]+", matches[-1].group(1)) if w in CUSTOMERS]
        return ([names[0]] if names else None), format_ok
    if problem["question_type"] == "customer_totals":
        # Models sometimes put one customer per line after "Answer:", so read to the end.
        values = customer_values(text[matches[-1].start():])
        prediction = [values.get(t) for t in problem["targets"]]
        return (None if all(v is None for v in prediction) else prediction), format_ok
    numbers = [float(n.replace(",", "")) for n in NUMBER.findall(matches[-1].group(1))]
    # An average given with decimals is rounded down as the question asks.
    return ([math.floor(numbers[-1])] if numbers else None), format_ok


def extract_report(text):
    """Return everything after the first REPORT: marker, dropping markers that repeat per line."""
    match = REPORT_LINE.search(text)
    if not match:
        return None
    report = REPORT_LINE.sub("", text[match.end():]).strip().strip("*`").strip()
    return report or None


def merge_reports(problem, reports):
    """Merge the oracle instruction's reports in code, or return None if any is unreadable."""
    kind = problem["question_type"]
    if kind == "total":
        totals = [re.search(r"total\s*=\s*\**\s*(-?\d+)", r or "", re.I) for r in reports]
        return None if None in totals else [sum(int(m.group(1)) for m in totals)]
    if kind == "average":
        sums, counts = 0, 0
        for r in reports:
            total = re.search(r"total\s*=\s*\**\s*(-?\d+)", r or "", re.I)
            count = re.search(r"count\s*=\s*\**\s*(-?\d+)", r or "", re.I)
            if not (total and count):
                return None
            sums, counts = sums + int(total.group(1)), counts + int(count.group(1))
        return [sums // counts] if counts else None
    if kind == "distinct":
        buyers = set()
        for r in reports:
            match = re.search(r"customers\s*=\s*(.*)", r or "", re.I)
            if not match:
                return None
            buyers |= {w for w in re.findall(r"[A-Za-z]+", match.group(1)) if w in CUSTOMERS}
        return [len(buyers)]
    spent = {}
    for r in reports:
        if r is None:
            return None
        for name, value in customer_values(r).items():
            spent[name] = spent.get(name, 0) + value
    if not spent:
        return None
    if kind == "top_customer":
        return [max(spent, key=spent.get)]
    if kind == "above":
        return [sum(v > problem["threshold"] for v in spent.values())]
    return [spent.get(t) for t in problem["targets"]]


def finish(problem, budget, calls, prediction, **fields):
    """Score a prediction with None for missing values and total every call's tokens."""
    answer = problem["answer"]
    hits = [p == a for p, a in zip(prediction or [None] * len(answer), answer)]
    if "status" not in fields:
        fields["status"] = "correct" if all(hits) else "wrong_answer"
    if len(answer) == 1:
        # One slip anywhere makes a single number wrong, so the error size shows how close it was.
        value = prediction[0] if prediction else None
        fields["abs_error"] = (abs(value - answer[0]) if isinstance(value, (int, float))
                               and isinstance(answer[0], (int, float)) else None)
    input_tokens = sum(c["input_tokens"] for c in calls)
    output_tokens = sum(c["output_tokens"] for c in calls)
    return {
        **problem, **fields, "prediction": prediction, "correct": all(hits),
        "target_accuracy": sum(hits) / len(hits), "calls": calls, "budget": budget,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens, "charged_tokens": spent(calls),
    }


def answer_messages(problem, prompt=ANSWER_PROMPT):
    return [{"role": "system", "content": prompt.format(form=problem["answer_format"])},
            {"role": "user", "content": problem["prompt"]}]


def reply_status(reply, prediction):
    if reply["stop_reason"] != "stop":
        return reply["stop_reason"]
    return "format_error" if prediction is None else "answered"


def single_steps(problem, budget, seed, prompt=ANSWER_PROMPT):
    (reply,) = yield [{"messages": answer_messages(problem, prompt), "cap": budget, "seed": seed}]
    prediction, format_ok = parse_answer(reply["final_text"], problem)
    status = reply_status(reply, prediction)
    fields = {"format_ok": format_ok}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, [reply], prediction, **fields)


def ensemble_steps(problem, budget, seed, attempts=3, prompt=ANSWER_PROMPT):
    base, remainder = divmod(budget, attempts)
    caps = [base] * (attempts - remainder) + [base + 1] * remainder
    replies = yield [{"messages": answer_messages(problem, prompt), "cap": cap, "seed": seed + i}
                     for i, cap in enumerate(caps)]
    width = len(problem["targets"])
    votes = []
    for reply in replies:
        prediction, _ = parse_answer(reply["final_text"], problem)
        reply["status"] = reply_status(reply, prediction)
        reply["vote"] = prediction if reply["status"] == "answered" else None
        votes.append(reply["vote"] or [None] * width)
    # Each target takes the value at least two attempts agree on, as in run_wide.py.
    prediction = []
    for column in zip(*votes):
        counts = Counter(v for v in column if v is not None).most_common(1)
        prediction.append(counts[0][0] if counts and counts[0][1] * 2 > attempts else None)
    any_correct = [a in column for column, a in zip(zip(*votes), problem["answer"])]
    fields = {"any_correct_targets": sum(any_correct) / width}
    if None in prediction:
        fields["status"] = "no_majority"
    return finish(problem, budget, list(replies), prediction, **fields)


def store_total(problem, report):
    """Read a store's total from its worker's oracle report, or None if it is unreadable."""
    if report is None:
        return None
    if problem["question_type"] == "total":
        match = TOTAL.search(report)
        return int(match.group(1)) if match else None
    values = customer_values(report)
    return sum(values.values()) if values else None


def worker_steps(problem, instruction, cap, seed, calls, system=WORK_PROMPT):
    """Give every store's ledger to its own worker, one parallel round per link level.

    A store with a linked row waits for the store it refers to, and its worker is told that
    store's total as read from that worker's report, so upstream slips carry downstream.
    """
    links = {l["store"]: l for l in problem.get("links", [])}
    reports = {}
    for level in range(max((l["level"] for l in links.values()), default=0) + 1):
        stores = [i for i in range(1, len(problem["stores"]) + 1)
                  if links.get(i, {"level": 0})["level"] == level]
        requests = []
        for i in stores:
            content = f"{instruction}\n\n{problem['stores'][i - 1]}"
            if i in links:
                # Stated before the ledger, workers began their running total with this number.
                source = links[i]["source"]
                total = store_total(problem, reports[source])
                given = (f"Store {source}'s total is {total}." if total is not None else
                         f"Store {source}'s total is unknown: its report is missing.")
                content += (f"\n\n{given} It is not a row of this ledger; use it only to work "
                            f"out the amount of the row that refers to Store {source}.")
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": content}]
            requests.append({"messages": messages, "cap": cap, "seed": seed + i})
        replies = yield requests
        for i, request, reply in zip(stores, requests, replies):
            report = extract_report(reply["final_text"]) if reply["stop_reason"] == "stop" else None
            status = reply_status(reply, report)
            calls.append({"stage": "worker", "store": i, "level": level,
                          "messages": request["messages"], **reply, "status": status,
                          "report": report})
            reports[i] = report
    return [reports[i] for i in range(1, len(problem["stores"]) + 1)]


def given_total(source, report):
    """Tell a worker another store's total, read from that store's report."""
    match = STORE_TOTAL.search(report or "")
    given = (f"Store {source}'s total is {match.group(1)}." if match else
             f"Store {source}'s total is unknown: its report is missing.")
    return (f"\n\n{given} It is not a row of this ledger; use it only to work out the amount "
            f"of the row that refers to Store {source}.")


def linked_worker_steps(problem, instruction, budget, seed, calls, needs=None):
    """Run workers in rounds, giving each store the totals of the stores it needs.

    With needs (store to set of stores, from a planner), a worker waits for those stores. Without
    it, every worker starts at once, and a worker that writes NEED: Store j runs again once j has
    reported. Each round splits the budget left after the reconstructor's share over the stores
    still without a report, since rerun calls are not known in advance.
    """
    k = len(problem["stores"])
    discover = needs is None
    needs = {i: set(needs.get(i, ())) if needs else set() for i in range(1, k + 1)}
    system = WORK_PROMPT + DISCOVER_RULE if discover else WORK_PROMPT
    held = budget // RECONSTRUCT_SHARE
    done, runs = {}, Counter()
    for round_no in range(1, 2 * k + 2):
        ready = [i for i in range(1, k + 1) if i not in done and needs[i] <= set(done)]
        if not ready:
            break
        left = budget - held - sum(c["total_tokens"] for c in calls)
        cap = max(left, 0) // (k - len(done))
        requests = []
        for i in ready:
            content = f"{instruction}\n\n{problem['stores'][i - 1]}"
            content += "".join(given_total(j, done[j]) for j in sorted(needs[i]))
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": content}]
            requests.append({"messages": messages, "cap": cap, "seed": seed + i + k * runs[i]})
            runs[i] += 1
        replies = yield requests
        for i, request, reply in zip(ready, requests, replies):
            text = reply["final_text"] if reply["stop_reason"] == "stop" else ""
            asked = {int(j) for j in NEED.findall(text)} if discover else set()
            new = {j for j in asked if 1 <= j <= k and j != i} - needs[i]
            report = None if new else extract_report(text)
            status = "need" if new else reply_status(reply, report)
            calls.append({"stage": "worker", "store": i, "round": round_no,
                          "given": sorted(needs[i]), "need": sorted(new),
                          "messages": request["messages"], **reply, "status": status,
                          "report": report})
            if new:
                needs[i] |= new
            else:
                done[i] = report
    # A cycle of needs, or the round limit, leaves stores without a report.
    return [done.get(i) for i in range(1, k + 1)]


def link_scores(problem, found):
    """Compare (store, source) pairs a system found with the true links."""
    true = {(l["store"], l["source"]) for l in problem.get("links", [])}
    hit = len(true & found)
    return {"link_recall": hit / len(true) if true else None,
            "link_precision": hit / len(found) if found else None}


def acyclic_needs(pairs, k):
    """Keep planned (store, source) pairs in order, dropping any that would close a cycle."""
    needs = {}
    def reaches(a, b):
        stack, seen = [a], set()
        while stack:
            x = stack.pop()
            if x == b:
                return True
            if x not in seen:
                seen.add(x)
                stack.extend(needs.get(x, ()))
        return False
    for a, b in pairs:
        if 1 <= a <= k and 1 <= b <= k and a != b and not reaches(b, a):
            needs.setdefault(a, set()).add(b)
    return needs


def team_messages(system, problem, instruction, items):
    """Show labelled reports, such as ("Store 3", text) or ("Stores 1-4", text), with context."""
    body = "\n\n".join(f"{label} report:\n{r or '(no report)'}" for label, r in items)
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Question: {problem['question']}\n\n"
                                        f"Instruction given to each worker:\n{instruction}\n\n"
                                        f"{body}"}]


def reconstruct_steps(problem, instruction, items, cap, seed, calls, template=RECONSTRUCT_PROMPT):
    system = template.format(form=problem["answer_format"])
    messages = team_messages(system, problem, instruction, items)
    (reply,) = yield [{"messages": messages, "cap": cap, "seed": seed, "job": "merge"}]
    prediction, format_ok = parse_answer(reply["final_text"], problem)
    calls.append({"stage": "reconstructor", "messages": messages, **reply,
                  "status": reply_status(reply, prediction)})
    return prediction, reply_status(reply, prediction)


def merge_steps(problem, instruction, reports, budget, seed, calls, tree,
                prompts=(RECONSTRUCT_PROMPT, MERGE_PROMPT), fan_in=FAN_IN, final=None, per=1):
                prompts=(RECONSTRUCT_PROMPT, MERGE_PROMPT), fan_in=FAN_IN, final=None):
    """Merge worker reports in one reconstructor call, or in a tree of mergers when tree is set.

    Each tree level runs its mergers in parallel, and the budget left after the workers is
    split evenly over the merge calls still to come. final, if given, replaces the
    reconstructor: a generator function of the labelled items, the budget left, and the seed.
    per is the number of consecutive stores each report covers.
    """
    def label(lo, hi):
        return f"Store {lo}" if lo == hi else f"Stores {lo}-{hi}"

    items = [(((i - 1) * per + 1, i * per), r) for i, r in enumerate(reports, start=1)]
    sizes, m = [], len(items)
    while tree and m > fan_in:
        m = math.ceil(m / fan_in)
        sizes.append(m)
    pending = sum(sizes) + 1
    seed += 1 + len(reports)
    for level, size in enumerate(sizes, start=1):
        left = budget - spent(calls)
        groups = [items[g * fan_in:(g + 1) * fan_in] for g in range(size)]
        requests = []
        for g, group in enumerate(groups):
            messages = team_messages(prompts[1], problem, instruction,
                                     [(label(*span), r) for span, r in group])
            requests.append({"messages": messages, "cap": left // pending, "seed": seed + g,
                             "job": "merge"})
        replies = yield requests
        seed += len(groups)
        pending -= len(groups)
        merged = []
        for group, request, reply in zip(groups, requests, replies):
            report = extract_report(reply["final_text"]) if reply["stop_reason"] == "stop" else None
            span = (group[0][0][0], group[-1][0][1])
            calls.append({"stage": "merger", "level": level, "stores": list(span),
                          "messages": request["messages"], **reply,
                          "status": reply_status(reply, report), "report": report})
            merged.append((span, report))
        items = merged
    left = budget - spent(calls)
    if final:
        return (yield from final([(label(*span), r) for span, r in items], left, seed))
    return (yield from reconstruct_steps(
        problem, instruction, [(label(*span), r) for span, r in items], left, seed, calls,
        prompts[0]))


def spent(calls):
    """Tokens charged so far: a prompt prefix shared by a round's calls is charged once."""
    return sum(c["total_tokens"] - c.get("shared_tokens", 0) for c in calls)


def report_fields(calls):
    workers = [c for c in calls if c["stage"] == "worker"]
    return {"worker_reports": sum(c["report"] is not None for c in workers) / len(workers)}


def oracle_steps(problem, budget, seed, work_prompt=WORK_PROMPT):
    """Workers follow the correct instruction and code merges their reports."""
    calls = []
    cap = budget // len(problem["stores"])
    reports = yield from worker_steps(problem, problem["oracle_instruction"], cap, seed, calls,
                                      work_prompt)
    prediction = merge_reports(problem, reports)
    fields = report_fields(calls)
    if prediction is None:
        fields["status"] = "bad_report"
    return finish(problem, budget, calls, prediction, **fields)


def reconstruct_oracle_steps(problem, budget, seed, tree=False, work_prompt=WORK_PROMPT,
                             merge_prompts=(RECONSTRUCT_PROMPT, MERGE_PROMPT), fan_in=FAN_IN):
    """Workers follow the correct instruction and a model merges their reports."""
    calls = []
    held = budget // RECONSTRUCT_SHARE
    cap = (budget - held) // len(problem["stores"])
    instruction = problem["oracle_instruction"]
    reports = yield from worker_steps(problem, instruction, cap, seed, calls, work_prompt)
    code_merge = merge_reports(problem, reports)
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed, calls, tree, merge_prompts, fan_in)
    fields = {**report_fields(calls), "code_merge_correct": code_merge == problem["answer"]}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def hierarchy_steps(problem, budget, seed, tree=False, plan_prompt=PLAN_PROMPT,
                    work_prompt=WORK_PROMPT, merge_prompts=(RECONSTRUCT_PROMPT, MERGE_PROMPT),
                    fan_in=FAN_IN):
    """A planner writes the worker instruction, workers report, and a model merges the reports."""
    example = problem["stores"][0]
    messages = [{"role": "system", "content": plan_prompt},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{example}\n\nQuestion: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    instruction = reply["final_text"] if reply["stop_reason"] == "stop" else ""
    if not instruction:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    held = budget // RECONSTRUCT_SHARE
    cap = (budget - reply["total_tokens"] - held) // len(problem["stores"])
    reports = yield from worker_steps(problem, instruction, cap, seed, calls, work_prompt)
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed, calls, tree, merge_prompts, fan_in)
    fields = {**report_fields(calls), "instruction": instruction}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def parse_json_protocol(text):
    """Read a planner's fields and merge instruction, or None if the JSON lacks them."""
    spec = json_object(text or "")
    if not spec or not isinstance(spec.get("fields"), list) or not spec.get("merge"):
        return None
    # Planners often wrote the merge instruction as an object; the mergers read it as written.
    merge = spec["merge"] if isinstance(spec["merge"], str) else json.dumps(spec["merge"])
    fields = []
    for field in spec["fields"]:
        if not (isinstance(field, dict) and isinstance(field.get("name"), str)
                and field["name"].isidentifier() and field.get("kind") in JSON_KINDS):
            return None
        fields.append({"name": field["name"], "kind": field["kind"],
                       "compute": str(field.get("compute", ""))})
    return {"fields": fields, "merge": merge} if fields else None


def json_instructions(protocol):
    """The workers' instruction, and the mergers' view: the same plus how to combine."""
    lines = [f"- {f['name']} ({f['kind']}): {f['compute']}" for f in protocol["fields"]]
    shape = ", ".join(f'"{f["name"]}": {JSON_KINDS[f["kind"]]}' for f in protocol["fields"])
    work = ("Compute these fields from your store's ledger:\n" + "\n".join(lines)
            + f"\n\nReport them in exactly this form: {{{shape}}}")
    return work, work + f"\n\nHow to combine the reports: {protocol['merge']}"


def json_steps(problem, budget, seed, tree=False, work_prompt=MIN_JSON_WORK_PROMPT,
               merge_prompts=(MIN_RECONSTRUCT_PROMPT, MIN_MERGE_PROMPT)):
    """A planner writes JSON fields and a merge instruction, workers report JSON, agents merge."""
    example = problem["stores"][0]
    messages = [{"role": "system", "content": JSON_PLAN_PROMPT},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{example}\n\nQuestion: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    protocol = parse_json_protocol(reply["final_text"]) if reply["stop_reason"] == "stop" else None
    if protocol is None:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    work, merge = json_instructions(protocol)
    held = budget // RECONSTRUCT_SHARE
    cap = (budget - reply["total_tokens"] - held) // len(problem["stores"])
    yield from worker_steps(problem, work, cap, seed, calls, work_prompt)
    # As in schema_steps, JSON is recognisable on its own, so output without REPORT: still counts.
    reports = [next((c["report"] or (c["final_text"] if c["stop_reason"] == "stop" else None))
                    for c in calls if c["stage"] == "worker" and c["store"] == i)
               for i in range(1, len(problem["stores"]) + 1)]
    prediction, status = yield from merge_steps(
        problem, merge, reports, budget, seed, calls, tree, merge_prompts)
    fields = {**report_fields(calls), "protocol": protocol, "instruction": work}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def peer_prose_steps(problem, budget, seed, tree=True, work_prompt=MIN_WORK_PROMPT,
                     merge_prompts=(MIN_RECONSTRUCT_PROMPT, MIN_MERGE_PROMPT)):
    """No leader: PEERS workers each propose a prose instruction from their own ledger, the same
    peers vote, every store's worker follows the winner, and agents merge the reports."""
    k = len(problem["stores"])
    peers = range(1, min(PEERS, k) + 1)
    intro = f"There are {k} stores with {problem['rows']} rows each."
    requests = [{"messages": [{"role": "system", "content": PEER_PLAN_PROMPT},
                              {"role": "user", "content": f"{intro} The ledger you see:\n"
                                                          f"{problem['stores'][i - 1]}\n\n"
                                                          f"Question: {problem['question']}"}],
                 "cap": budget // (2 * PLAN_SHARE), "seed": seed + i, "job": "plan"}
                for i in peers]
    replies = yield requests
    calls, proposals = [], []
    for i, request, reply in zip(peers, requests, replies):
        ok = reply["stop_reason"] == "stop" and bool((reply["final_text"] or "").strip())
        calls.append({"stage": "proposer", "store": i, "messages": request["messages"], **reply,
                      "status": "proposed" if ok else "invalid_plan"})
        if ok:
            proposals.append(reply["final_text"].strip())
    if not proposals:
        return finish(problem, budget, calls, None, status="invalid_plan", failed_stage="proposer")
    seed += k + 1
    votes = Counter()
    if len(proposals) > 1:
        requests, orders = [], []
        for n, i in enumerate(peers):
            # Rotated per voter, as in peer_steps, so no instruction is always listed first.
            order = [(n + j) % len(proposals) for j in range(len(proposals))]
            ballot = "\n\n".join(f"Instruction {m}:\n{proposals[j]}" for m, j in enumerate(order, 1))
            requests.append({"messages": [{"role": "system", "content": PEER_VOTE_PROMPT},
                                          {"role": "user", "content": f"{intro} The ledger you "
                                           f"see:\n{problem['stores'][i - 1]}\n\nQuestion: "
                                           f"{problem['question']}\n\n{ballot}"}],
                             "cap": budget // (2 * PLAN_SHARE), "seed": seed + i, "job": "plan"})
            orders.append(order)
        replies = yield requests
        for i, order, request, reply in zip(peers, orders, requests, replies):
            picks = [int(n) for n in VOTE.findall(reply["final_text"] or "")]
            shown = picks[-1] if picks and 1 <= picks[-1] <= len(proposals) else None
            pick = order[shown - 1] + 1 if shown else None
            calls.append({"stage": "voter", "store": i, "messages": request["messages"], **reply,
                          "shown_vote": shown, "vote": pick})
            if pick:
                votes[pick] += 1
        seed += k + 1
    top = max(votes.values(), default=0)
    winner = min((n for n in votes if votes[n] == top), default=1)
    instruction = proposals[winner - 1]
    held = budget // RECONSTRUCT_SHARE
    cap = (budget - sum(c["total_tokens"] for c in calls) - held) // k
    reports = yield from worker_steps(problem, instruction, cap, seed, calls, work_prompt)
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed, calls, tree, merge_prompts)
    fields = {**report_fields(calls), "instruction": instruction, "proposals": len(proposals),
              "winner": winner, "votes": dict(votes)}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


_TRACE_MERGE = (TRACE_RECONSTRUCT_PROMPT, TRACE_MERGE_PROMPT)


def after_marker(text):
    """The text after the last FINAL INSTRUCTION: line, or None if there is no such line."""
    found = list(FINAL_INSTRUCTION.finditer(text or ""))
    return (text[found[-1].end():].strip().strip("`").strip() or None) if found else None


def rehearse_steps(problem, budget, seed, backward=False, rehearse=True, tree=True,
                   plan_prompt=MIN_PLAN_PROMPT, merge_prompts=None):
    """A leader plans (optionally backwards), rehearses the plan on two stores and revises it,
    then every store's worker follows it and a tree of agents merges. Trace prompts throughout."""
    k = len(problem["stores"])
    example = problem["stores"][0]
    messages = [{"role": "system", "content": BACKWARD_PLAN_PROMPT if backward else plan_prompt},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{example}\n\nQuestion: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    text = reply["final_text"] if reply["stop_reason"] == "stop" else ""
    instruction = (after_marker(text) or text.strip()) if backward else text.strip()
    if not instruction:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    draft = instruction
    if rehearse:
        pair = problem["stores"][:2]
        rehearsal = {**problem, "stores": pair, "width": 2}
        reports = yield from worker_steps(rehearsal, instruction, budget // (4 * PLAN_SHARE),
                                          seed + 100, calls, TRACE_WORK_PROMPT)
        for c in calls:
            if c["stage"] == "worker":
                c["stage"] = "rehearsal_worker"
        _, _ = yield from reconstruct_steps(
            problem, instruction, [(f"Store {i}", r) for i, r in enumerate(reports, 1)],
            budget // (2 * PLAN_SHARE), seed + 200, calls, TRACE_RECONSTRUCT_PROMPT)
        calls[-1]["stage"] = "rehearsal_reconstructor"
        shown = "\n\n".join(f"Store {i} worker's output:\n{c['final_text'] or '(none)'}"
                             for i, c in enumerate((c for c in calls
                                                    if c["stage"] == "rehearsal_worker"), 1))
        review = [{"role": "system", "content": REHEARSE_PROMPT},
                  {"role": "user", "content": f"Question: {problem['question']}\n\n"
                                              f"Instruction:\n{instruction}\n\n"
                                              + "\n\n".join(pair) + f"\n\n{shown}\n\n"
                                              f"Reconstructor's output:\n"
                                              f"{calls[-1]['final_text'] or '(none)'}"}]
        (reply,) = yield [{"messages": review, "cap": budget // PLAN_SHARE, "seed": seed + 300,
                           "job": "plan"}]
        revised = after_marker(reply["final_text"]) if reply["stop_reason"] == "stop" else None
        calls.append({"stage": "reviser", "messages": review, **reply, "revised": bool(revised)})
        instruction = revised or instruction
    held = budget // RECONSTRUCT_SHARE
    cap = (budget - sum(c["total_tokens"] for c in calls) - held) // k
    reports = yield from worker_steps(problem, instruction, cap, seed, calls, TRACE_WORK_PROMPT)
    prediction, status = yield from merge_steps(problem, instruction, reports, budget, seed, calls,
                                                tree, merge_prompts or _TRACE_MERGE)
    fields = {**report_fields(calls), "instruction": instruction, "draft_instruction": draft,
              "revised": instruction != draft}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def pilot_steps(problem, budget, seed, tree=False):
    """As hierarchy, but one worker first tries the draft instruction on the planner's example
    ledger, and the planner checks that worker's output and revises the instruction."""
    example = problem["stores"][0]
    k = len(problem["stores"])
    messages = [{"role": "system", "content": PLAN_PROMPT},
                {"role": "user", "content": f"There are {k} stores with {problem['rows']} rows "
                                            f"each. One ledger looks like this:\n{example}\n\n"
                                            f"Question: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    draft = reply["final_text"] if reply["stop_reason"] == "stop" else ""
    if not draft:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    held = budget // RECONSTRUCT_SHARE
    # The pilot gets a worker's share, counting it as one more store.
    cap = (budget - reply["total_tokens"] - held - budget // PLAN_SHARE) // (k + 1)
    messages = [{"role": "system", "content": WORK_PROMPT},
                {"role": "user", "content": f"{draft}\n\n{example}"}]
    (pilot,) = yield [{"messages": messages, "cap": cap, "seed": seed + 1}]
    calls.append({"stage": "pilot", "messages": messages, **pilot,
                  "status": reply_status(pilot, extract_report(pilot["final_text"] or ""))})
    output = pilot["final_text"] or ""
    if pilot["stop_reason"] != "stop":
        output += "\n(The worker ran out of tokens here.)"
    messages = [{"role": "system", "content": REVISE_PROMPT},
                {"role": "user", "content": f"Question: {problem['question']}\n\nYour "
                                            f"instruction:\n{draft}\n\nThe ledger:\n{example}"
                                            f"\n\nThe worker's output:\n{output}"}]
    (revision,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed + 2,
                          "job": "plan"}]
    calls.append({"stage": "reviser", "messages": messages, **revision})
    # A failed revision leaves the draft in place rather than ending the run.
    revised = revision["stop_reason"] == "stop" and bool(revision["final_text"].strip())
    instruction = revision["final_text"] if revised else draft
    spent = sum(c["total_tokens"] for c in calls)
    cap = (budget - spent - held) // k
    reports = yield from worker_steps(problem, instruction, cap, seed + 2, calls)
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed + 2, calls, tree)
    fields = {**report_fields(calls), "instruction": instruction, "draft_instruction": draft,
              "revised": revised}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


SCHEMA_COMBINE = {"sum": sum, "min": min, "max": max}
REDUCES = ("none", "each", "count", "top")
# The reduce protocol also allows comparisons, worth 1 if true and 0 if false, for "count".
COMPARE = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
           ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b}
FORMULA_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Constant,
                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub)
ARITHMETIC = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
              ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def json_objects(text):
    """Yield each top-level JSON object in text, ignoring prose and code fences around them."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            value, end = None, start + 1
        if isinstance(value, dict):
            yield value
        start = text.find("{", end)


def json_object(text):
    return next(json_objects(text), None)


def as_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return float(value.replace(",", ""))
        except ValueError:
            return None
    return None


def parse_protocol(text, reduce=False):
    """Read a planner's JSON protocol, or None if a field or the answer formula is malformed.

    With reduce, the protocol also says how per-customer formula values become the answer.
    """
    return check_protocol(text, reduce)[0]


def check_protocol(text, reduce=False):
    """Return (protocol, None), or (None, what is wrong) in words a planner can act on."""
    spec = json_object(text)
    if not spec or not isinstance(spec.get("fields"), list) or not isinstance(spec.get("answer"), str):
        return None, ("no JSON object with a \"fields\" list and an \"answer\" string was found")
    if reduce and spec.get("reduce", "none") not in REDUCES:
        return None, f"\"reduce\" must be one of {', '.join(REDUCES)}, not {spec.get('reduce')!r}"
    fields = {}
    for field in spec["fields"]:
        if not isinstance(field, dict):
            return None, "each entry of \"fields\" must be an object"
        name, kind, combine = field.get("name"), field.get("kind"), field.get("combine", "sum")
        if not (isinstance(name, str) and name.isidentifier()):
            return None, f"field name {name!r} is not a short identifier"
        if kind not in ("number", "per_customer"):
            return None, f"field {name}: kind must be number or per_customer, not {kind!r}"
        if combine not in SCHEMA_COMBINE:
            return None, (f"field {name}: combine must be sum, min, or max, not {combine!r}; "
                          "to count rows or customers, have workers report counts and sum them, "
                          "or report 1 or 0 and combine with max")
        fields[name] = {"kind": kind, "combine": combine, "compute": str(field.get("compute", ""))}
    if not fields:
        return None, "the protocol has no fields"
    try:
        formula = ast.parse(spec["answer"], mode="eval")
    except SyntaxError:
        return None, f"the answer formula {spec['answer']!r} is not a valid arithmetic expression"
    nodes = list(ast.walk(formula))
    allowed = FORMULA_NODES + ((ast.Compare,) + tuple(COMPARE) if reduce else ())
    if any(isinstance(n, ast.Call) for n in nodes):
        return None, ("the answer formula calls a function; it may use only field names, "
                      "numbers, + - * /" + (", > >= < <=" if reduce else "") + " and parentheses, "
                      "because code already combines fields across stores"
                      + (" and \"reduce\" does any counting or picking" if reduce else ""))
    if not all(isinstance(n, allowed) for n in nodes):
        return None, ("the answer formula may use only field names, numbers, + - * /"
                      + (", > >= < <=" if reduce else "") + " and parentheses")
    if any(isinstance(n, ast.Compare) and len(n.ops) != 1 for n in nodes):
        return None, "the answer formula chains comparisons; use one comparison"
    unknown = sorted({n.id for n in nodes if isinstance(n, ast.Name) and n.id not in fields})
    if unknown:
        return None, f"the answer formula uses {', '.join(unknown)}, which is not a field name"
    if any(isinstance(n, ast.Constant) and (isinstance(n.value, bool)
                                            or not isinstance(n.value, (int, float)))
           for n in nodes):
        return None, "the answer formula has a constant that is not a number"
    protocol = {"fields": fields, "answer": spec["answer"]}
    if reduce:
        protocol["reduce"] = spec.get("reduce", "none")
    return protocol, None


def protocol_instruction(protocol):
    """The workers see each field's name, kind, and what to compute, not how code combines it."""
    lines = [f"- {name} ({f['kind']}): {f['compute']}" for name, f in protocol["fields"].items()]
    # Workers left out the field name around a per_customer map until shown the exact shape.
    shape = ", ".join(f'"{name}": ' + ("<number>" if f["kind"] == "number" else
                                        '{"<customer>": <number>, ...}')
                      for name, f in protocol["fields"].items())
    return ("Compute these fields from your store's ledger:\n" + "\n".join(lines)
            + f"\n\nReport them in exactly this form: {{{shape}}}")


def schema_values(report, protocol):
    """Read a worker's JSON report, or None if any field is missing or not a number.

    Workers sometimes split the report into one object per field, so later objects add to it.
    """
    data = {}
    for obj in json_objects(report or ""):
        data.update(obj)
    values = {}
    for name, field in protocol["fields"].items():
        value = data.get(name)
        if field["kind"] == "number":
            value = as_number(value)
            if value is None:
                return None
        else:
            if not isinstance(value, dict):
                return None
            value = {str(c).strip().lower(): as_number(v) for c, v in value.items()}
            if None in value.values():
                return None
        values[name] = value
    return values


def evaluate(node, env):
    """Evaluate a formula that parse_protocol has checked holds only arithmetic on fields."""
    if isinstance(node, ast.Expression):
        return evaluate(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        return -evaluate(node.operand, env)
    if isinstance(node, ast.Compare):
        return int(COMPARE[type(node.ops[0])](evaluate(node.left, env),
                                              evaluate(node.comparators[0], env)))
    return ARITHMETIC[type(node.op)](evaluate(node.left, env), evaluate(node.right, env))


def schema_answer(problem, protocol, values):
    """Combine every store's fields in code and apply the formula, per customer if asked."""
    combined = {}
    for name, field in protocol["fields"].items():
        combine = SCHEMA_COMBINE[field["combine"]]
        if field["kind"] == "number":
            combined[name] = combine(v[name] for v in values)
        else:
            customers = {c for v in values for c in v[name]}
            combined[name] = {c: combine(v[name][c] for v in values if c in v[name])
                              for c in customers}
    formula = ast.parse(protocol["answer"], mode="eval")

    def value(env):
        # A per_customer field in a one-number formula has no single value, so it fails here.
        try:
            result = evaluate(formula, env)
            return math.floor(result) if isinstance(result, (int, float)) else None
        except (KeyError, TypeError, ZeroDivisionError, OverflowError, ValueError):
            return None

    def per_customer(name):
        return value({n: c.get(name.lower(), 0) if isinstance(c, dict) else c
                      for n, c in combined.items()})

    reduce = protocol.get("reduce")
    if reduce in ("count", "top"):
        # A customer absent from every report has no row anywhere, so it cannot count or top.
        names = sorted({c for v in combined.values() if isinstance(v, dict) for c in v})
        scores = {c: per_customer(c) for c in names}
        if None in scores.values():
            return None
        if reduce == "count":
            return [sum(v > 0 for v in scores.values())]
        if not scores:
            return None
        best = max(scores.values())
        tops = [c for c, v in scores.items() if v == best]
        return [tops[0].capitalize()] if len(tops) == 1 else None
    if reduce == "each" or (reduce is None and problem["question_type"] == "customer_totals"):
        prediction = [per_customer(t) for t in problem["targets"]]
        return None if all(p is None for p in prediction) else prediction
    result = value({n: c for n, c in combined.items() if not isinstance(c, dict)})
    return None if result is None else [result]


def schema_steps(problem, budget, seed, work_prompt=SCHEMA_WORK_PROMPT, reduce=False):
    """A planner writes a JSON protocol, workers report its fields as JSON, and code merges."""
    example = problem["stores"][0]
    messages = [{"role": "system", "content": PROTOCOL_PROMPT if reduce else SCHEMA_PROMPT},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{example}\n\nQuestion: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    protocol = (parse_protocol(reply["final_text"], reduce) if reply["stop_reason"] == "stop"
                else None)
    if protocol is None:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    instruction = protocol_instruction(protocol)
    # Code merges, so as in the oracle split nothing is held back for a merge call.
    cap = (budget - reply["total_tokens"]) // len(problem["stores"])
    yield from worker_steps(problem, instruction, cap, seed, calls, work_prompt)
    # The JSON is checkable on its own, so a worker that left out REPORT: is read from its output.
    texts = {c["store"]: c["report"] or (c["final_text"] if c["stop_reason"] == "stop" else None)
             for c in calls if c["stage"] == "worker"}
    values = [schema_values(texts[i], protocol) for i in range(1, len(problem["stores"]) + 1)]
    prediction = None if None in values else schema_answer(problem, protocol, values)
    fields = {**report_fields(calls), "protocol": protocol, "instruction": instruction,
              "valid_reports": sum(v is not None for v in values) / len(values)}
    if None in values:
        fields["status"] = "bad_report"
    elif prediction is None:
        fields["status"] = "bad_formula"
    return finish(problem, budget, calls, prediction, **fields)


CHECK_PROMPT = ("Code rejected this protocol: {error}. Write the corrected protocol. "
                "Return only the JSON.")


def comparable(values):
    """A worker's fields with zero entries dropped, so two reports of one store can be compared."""
    return {n: {c: x for c, x in v.items() if x} if isinstance(v, dict) else v
            for n, v in values.items()}


def ladder_steps(problem, budget, seed, check=False, repair=False, vote=False,
                 work_prompt=SCHEMA_WORK_PROMPT, plan_prompt=PROTOCOL_PROMPT):
    """The reduce protocol with code-to-model feedback added step by step.

    check: a rejected protocol goes back to the planner once with code's reason.
    repair: a store whose report is unreadable gets one more worker from the unused budget.
    vote: every store gets a second worker; where the two disagree, a third breaks the tie.
    """
    k = len(problem["stores"])
    example = problem["stores"][0]
    messages = [{"role": "system", "content": plan_prompt},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{example}\n\nQuestion: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    protocol, error = (check_protocol(reply["final_text"], True) if reply["stop_reason"] == "stop"
                       else (None, None))
    if protocol is None and check and error:
        # The cap check counts only a system and a user message, so the retry is one user turn.
        retry = [messages[0], {"role": "user", "content": messages[1]["content"]
                               + "\n\nYour protocol:\n" + reply["final_text"] + "\n\n"
                               + CHECK_PROMPT.format(error=error)}]
        (reply,) = yield [{"messages": retry, "cap": budget // PLAN_SHARE, "seed": seed + 1,
                           "job": "plan"}]
        calls.append({"stage": "planner_retry", "messages": retry, **reply, "error": error})
        protocol, error = (check_protocol(reply["final_text"], True)
                           if reply["stop_reason"] == "stop" else (None, None))
    if protocol is None:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner",
                      plan_error=error)
    instruction = protocol_instruction(protocol)
    used = sum(c["total_tokens"] for c in calls)
    cap = (budget - used) // k

    def run(stores, cap, seed, stage):
        """One parallel round of workers on the given stores; returns their parsed values."""
        requests = [{"messages": [{"role": "system", "content": work_prompt},
                                  {"role": "user",
                                   "content": f"{instruction}\n\n{problem['stores'][i - 1]}"}],
                     "cap": cap, "seed": seed + i} for i in stores]
        replies = yield requests
        out = {}
        for i, request, r in zip(stores, requests, replies):
            report = extract_report(r["final_text"]) if r["stop_reason"] == "stop" else None
            text = report or (r["final_text"] if r["stop_reason"] == "stop" else None)
            out[i] = schema_values(text, protocol)
            calls.append({"stage": stage, "store": i, "messages": request["messages"], **r,
                          "status": reply_status(r, report), "report": report,
                          "valid": out[i] is not None})
        return out

    def left(n):
        # What the calls so far have not spent, split over n workers, never above the first cap.
        return min(cap, (budget - sum(c["total_tokens"] for c in calls)) // max(n, 1))

    first = yield from run(range(1, k + 1), cap, seed, "worker")
    values = dict(first)
    if vote:
        second = yield from run(range(1, k + 1), left(k), seed + 1000, "second")
        split = []
        for i in range(1, k + 1):
            a, b = first[i], second[i]
            if a is not None and b is not None and comparable(a) == comparable(b):
                continue
            if a is None and b is not None:
                values[i] = b
            # Two readable reports that differ, or two unreadable ones, need a third.
            if (a is None) == (b is None):
                split.append(i)
        if split:
            third = yield from run(split, left(len(split)), seed + 2000, "tiebreak")
            for i in split:
                c, readable = third[i], [v for v in (first[i], second[i]) if v is not None]
                agree = [v for v in readable if c is not None and comparable(v) == comparable(c)]
                values[i] = agree[0] if agree else (readable[0] if readable else c)
    if repair:
        broken = [i for i in range(1, k + 1) if values[i] is None]
        if broken and left(len(broken)) > 0:
            fixed = yield from run(broken, left(len(broken)), seed + 3000, "repair")
            values.update({i: v for i, v in fixed.items() if v is not None})
    ordered = [values[i] for i in range(1, k + 1)]
    prediction = None if None in ordered else schema_answer(problem, protocol, ordered)
    fields = {**report_fields(calls), "protocol": protocol, "instruction": instruction,
              "valid_reports": sum(v is not None for v in ordered) / k,
              "plan_retried": any(c["stage"] == "planner_retry" for c in calls)}
    if None in ordered:
        fields["status"] = "bad_report"
    elif prediction is None:
        fields["status"] = "bad_formula"
    return finish(problem, budget, calls, prediction, **fields)


def peer_steps(problem, budget, seed, work_prompt=SCHEMA_WORK_PROMPT, reduce=False,
               propose_prompt=None):
    """No leader: PEERS workers each propose a protocol from their own ledger, the same peers
    vote among the valid proposals, and every store reports under the winner for code to merge."""
    k = len(problem["stores"])
    peers = range(1, min(PEERS, k) + 1)
    intro = f"There are {k} stores with {problem['rows']} rows each."
    requests = []
    for i in peers:
        system = propose_prompt or (PEER_PROTOCOL_PROMPT if reduce else PEER_PROMPT)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": f"{intro} The ledger you see:\n"
                                                f"{problem['stores'][i - 1]}\n\n"
                                                f"Question: {problem['question']}"}]
        requests.append({"messages": messages, "cap": budget // (2 * PLAN_SHARE),
                         "seed": seed + i, "job": "plan"})
    replies = yield requests
    calls, proposals = [], []
    for i, request, reply in zip(peers, requests, replies):
        protocol = (parse_protocol(reply["final_text"], reduce) if reply["stop_reason"] == "stop"
                    else None)
        calls.append({"stage": "proposer", "store": i, "messages": request["messages"], **reply,
                      "status": "proposed" if protocol else "invalid_plan"})
        if protocol:
            proposals.append(protocol)
    if not proposals:
        return finish(problem, budget, calls, None, status="invalid_plan", failed_stage="proposer")
    seed += k + 1
    votes = Counter()
    if len(proposals) > 1:
        # Voters picked the first protocol listed 22 of 24 times in a smoke test, so each voter
        # sees the ballot rotated by one more place, and its pick is mapped back.
        requests, orders = [], []
        for i in peers:
            order = [(n + i - 1) % len(proposals) for n in range(len(proposals))]
            orders.append(order)
            ballot = "\n\n".join(f"Protocol {n}:\n{json.dumps(proposals[j])}"
                                 for n, j in enumerate(order, start=1))
            messages = [{"role": "system", "content": VOTE_PROMPT},
                        {"role": "user", "content": f"{intro} The ledger you see:\n"
                                                    f"{problem['stores'][i - 1]}\n\nQuestion: "
                                                    f"{problem['question']}\n\n{ballot}"}]
            requests.append({"messages": messages, "cap": budget // (2 * PLAN_SHARE),
                             "seed": seed + i, "job": "plan"})
        replies = yield requests
        for i, order, request, reply in zip(peers, orders, requests, replies):
            picks = [int(n) for n in VOTE.findall(reply["final_text"] or "")]
            shown = picks[-1] if picks and 1 <= picks[-1] <= len(proposals) else None
            pick = order[shown - 1] + 1 if shown else None
            calls.append({"stage": "voter", "store": i, "messages": request["messages"], **reply,
                          "shown_vote": shown, "vote": pick})
            if pick:
                votes[pick] += 1
        seed += k + 1
    # Ties, and a round with no readable vote, go to the earliest proposal among the leaders.
    top = max(votes.values(), default=0)
    winner = min((n for n in votes if votes[n] == top), default=1)
    protocol = proposals[winner - 1]
    instruction = protocol_instruction(protocol)
    cap = (budget - sum(c["total_tokens"] for c in calls)) // k
    yield from worker_steps(problem, instruction, cap, seed, calls, work_prompt)
    texts = {c["store"]: c["report"] or (c["final_text"] if c["stop_reason"] == "stop" else None)
             for c in calls if c["stage"] == "worker"}
    values = [schema_values(texts[i], protocol) for i in range(1, k + 1)]
    prediction = None if None in values else schema_answer(problem, protocol, values)
    fields = {**report_fields(calls), "protocol": protocol, "instruction": instruction,
              "valid_reports": sum(v is not None for v in values) / len(values),
              "proposals": len(proposals), "winner": winner, "votes": dict(votes)}
    if None in values:
        fields["status"] = "bad_report"
    elif prediction is None:
        fields["status"] = "bad_formula"
    return finish(problem, budget, calls, prediction, **fields)


def schedule_steps(problem, budget, seed):
    """A planner reads every ledger, writes the instruction and which stores need which, workers
    run in that order, and a model merges the reports."""
    messages = [{"role": "system", "content": SCHEDULE_PROMPT},
                {"role": "user", "content": problem["prompt"]}]
    # The planner reads all ledgers, so B/8 would not even cover its prompt at 16 stores.
    (reply,) = yield [{"messages": messages, "cap": budget // 4, "seed": seed, "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    text = reply["final_text"] if reply["stop_reason"] == "stop" else ""
    pairs = [(int(a), int(b)) for a, b in NEEDS_LINE.findall(text)]
    instruction = NEEDS_LINE.sub("", text).strip()
    if not instruction:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    instruction += "\n" + STORE_TOTAL_LINE
    needs = acyclic_needs(pairs, len(problem["stores"]))
    reports = yield from linked_worker_steps(problem, instruction, budget, seed, calls, needs)
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed, calls, False)
    found = {(a, b) for a, bs in needs.items() for b in bs}
    fields = {"worker_reports": sum(r is not None for r in reports) / len(reports),
              **link_scores(problem, found), "instruction": instruction,
              "planned_needs": sorted(found)}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def discover_steps(problem, budget, seed):
    """A planner sees one ledger as in hierarchy, and workers ask for the totals they need."""
    example = problem["stores"][0]
    messages = [{"role": "system", "content": PLAN_PROMPT},
                {"role": "user", "content": f"There are {problem['width']} stores with "
                                            f"{problem['rows']} rows each. One ledger looks like "
                                            f"this:\n{example}\n\nQuestion: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "planner", "messages": messages, **reply}]
    instruction = reply["final_text"] if reply["stop_reason"] == "stop" else ""
    if not instruction:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="planner")
    instruction += "\n" + STORE_TOTAL_LINE
    reports = yield from linked_worker_steps(problem, instruction, budget, seed, calls)
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed, calls, False)
    workers = [c for c in calls if c["stage"] == "worker"]
    found = {(c["store"], j) for c in workers for j in c["need"]}
    # Rerun calls would count as missing reports, so count the stores that ended with one.
    fields = {"worker_reports": sum(r is not None for r in reports) / len(reports),
              **link_scores(problem, found), "instruction": instruction,
              "worker_calls": len(workers)}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def ceo_steps(problem, budget, seed, plan_prompt=CEO_PLAN_PROMPT,
              manager_plan_prompt=MANAGER_PLAN_PROMPT, work_prompt=WORK_PROMPT,
              manager_merge_prompt=MANAGER_MERGE_PROMPT, ceo_merge_prompt=CEO_MERGE_PROMPT):
    """A leader plans for managers, each manager plans for and merges one group of FAN_IN stores'
    workers, and the leader merges the group reports.

    The budget left after the leader's plan and merge share is split evenly over the groups.
    Within a group, the manager's plan and merge each get a MANAGER_SHARE share and the workers
    split the rest.
    """
    k = len(problem["stores"])
    groups = [list(range(g + 1, min(g + FAN_IN, k) + 1)) for g in range(0, k, FAN_IN)]
    labels = [f"Store {g[0]}" if len(g) == 1 else f"Stores {g[0]}-{g[-1]}" for g in groups]
    messages = [{"role": "system", "content": plan_prompt},
                {"role": "user", "content": f"There are {k} stores with {problem['rows']} rows "
                                            f"each, in {len(groups)} groups of up to {FAN_IN} "
                                            f"stores. One ledger looks like this:\n"
                                            f"{problem['stores'][0]}\n\n"
                                            f"Question: {problem['question']}"}]
    (reply,) = yield [{"messages": messages, "cap": budget // PLAN_SHARE, "seed": seed,
                       "job": "plan"}]
    calls = [{"stage": "ceo_plan", "messages": messages, **reply}]
    lead = reply["final_text"] if reply["stop_reason"] == "stop" else ""
    if not lead:
        status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
        return finish(problem, budget, calls, None, status=status, failed_stage="ceo_plan")
    share = (budget - reply["total_tokens"] - budget // CEO_MERGE_SHARE) // len(groups)
    seed += 1

    requests = []
    for g, (stores, label) in enumerate(zip(groups, labels)):
        messages = [{"role": "system", "content": manager_plan_prompt},
                    {"role": "user", "content": f"Question: {problem['question']}\n\n"
                                                f"Your group is {label}.\n\nYour leader's "
                                                f"instruction for the group report:\n{lead}\n\n"
                                                f"One of your group's ledgers looks like this:\n"
                                                f"{problem['stores'][stores[0] - 1]}"}]
        requests.append({"messages": messages, "cap": share // MANAGER_SHARE, "seed": seed + g,
                         "job": "manager"})
    replies = yield requests
    seed += len(groups)
    plans, spent = [], []
    for g, (request, reply) in enumerate(zip(requests, replies)):
        plan = reply["final_text"] if reply["stop_reason"] == "stop" else ""
        calls.append({"stage": "manager_plan", "group": g + 1, "messages": request["messages"],
                      **reply, "status": "planned" if plan else reply["stop_reason"]})
        plans.append(plan)
        spent.append(reply["total_tokens"])

    # Every group's workers run in the same round; a group whose plan failed has none.
    requests, owners = [], []
    for g, stores in enumerate(groups):
        if not plans[g]:
            continue
        cap = (share - spent[g] - share // MANAGER_SHARE) // len(stores)
        for i in stores:
            messages = [{"role": "system", "content": work_prompt},
                        {"role": "user", "content": f"{plans[g]}\n\n{problem['stores'][i - 1]}"}]
            requests.append({"messages": messages, "cap": cap, "seed": seed + i})
            owners.append((g, i))
    # A round with no calls would have no slowest call to time, so it is skipped.
    replies = (yield requests) if requests else []
    seed += k
    reports = {}
    for (g, i), request, reply in zip(owners, requests, replies):
        report = extract_report(reply["final_text"]) if reply["stop_reason"] == "stop" else None
        calls.append({"stage": "worker", "group": g + 1, "store": i,
                      "messages": request["messages"], **reply,
                      "status": reply_status(reply, report), "report": report})
        reports[i] = report
        spent[g] += reply["total_tokens"]

    requests, merging = [], []
    for g, stores in enumerate(groups):
        if not plans[g]:
            continue
        body = "\n\n".join(f"Store {i} report:\n{reports[i] or '(no report)'}" for i in stores)
        messages = [{"role": "system", "content": manager_merge_prompt},
                    {"role": "user", "content": f"Question: {problem['question']}\n\nYour "
                                                f"leader's instruction for the group report:\n"
                                                f"{lead}\n\nYour instruction to the workers:\n"
                                                f"{plans[g]}\n\n{body}"}]
        requests.append({"messages": messages, "cap": share - spent[g], "seed": seed + g,
                         "job": "manager"})
        merging.append(g)
    replies = (yield requests) if requests else []
    seed += len(groups)
    group_reports = [None] * len(groups)
    for g, request, reply in zip(merging, requests, replies):
        report = extract_report(reply["final_text"]) if reply["stop_reason"] == "stop" else None
        calls.append({"stage": "manager_merge", "group": g + 1, "messages": request["messages"],
                      **reply, "status": reply_status(reply, report), "report": report})
        group_reports[g] = report

    body = "\n\n".join(f"{label} group report:\n{r or '(no report)'}"
                        for label, r in zip(labels, group_reports))
    messages = [{"role": "system", "content": ceo_merge_prompt.format(form=problem["answer_format"])},
                {"role": "user", "content": f"Question: {problem['question']}\n\nInstruction "
                                            f"given to each manager:\n{lead}\n\n{body}"}]
    left = budget - sum(c["total_tokens"] for c in calls)
    (reply,) = yield [{"messages": messages, "cap": left, "seed": seed, "job": "merge"}]
    prediction, format_ok = parse_answer(reply["final_text"], problem)
    status = reply_status(reply, prediction)
    calls.append({"stage": "ceo_merge", "messages": messages, **reply, "status": status})
    fields = {"worker_reports": sum(r is not None for r in reports.values()) / k,
              "group_reports": sum(r is not None for r in group_reports) / len(groups),
              "instruction": lead}
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


# Harness v2: features the harness adds around a leader, none of which says how to do the task.
# R: two workers per store; where both report and differ, a checker first works the store alone,
# like a third worker, and only then sees their reports. Shown the workers' outputs at once, a
# checker repeated one worker's slip and endorsed it.
# C: the leader who writes the instruction answers from the merged reports, in the same conversation.
# F: before answering, the final agent may ask stores one round of questions.
# Q: a prompt prefix shared by a round's calls is charged once, as prompt caching bills it; without
# it, two copies of every worker do not fit the budget.
RECONCILE_TURN = (
    "Two other workers followed the same instruction on this ledger, and their reports differ:"
    "\n\n{reports}\n\nCompare their reports with yours and find out which parts are right by "
    "checking against the ledger. " + TRACE + " Then write a line starting with REPORT: followed "
    "by the correct report in the form the instruction asks for."
)
LEADER_PROMPT = MERGEABLE_PLAN_PROMPT.replace(
    "A reconstructor will then see the question, your instruction, and every worker's report, "
    "but not the ledgers, and must answer the question from the reports alone.",
    "Other agents will merge the workers' reports; later you will see the merged reports, but "
    "not the ledgers, and must answer the question from them alone.", 1).replace(
    "the reconstructor does that last step once", "you do that last step once", 1)
ASK_OPTION = ("If something you need is missing or looks wrong, you may ask first instead of "
              "answering: write only lines of the form ASK: Store <number>: <question> or "
              "ASK: all stores: <question>. Each store's worker still has its ledger and will "
              "reply, and then you answer.")
ASK = re.compile(r"^[\W_]*ASK[*_\s]*:[*_\s]*(all\s+stores|store\s+(\d+))[*_\s]*[:\-–]\s*(.+?)\s*$",
                 re.I | re.M)
ASK_SHARE = 8


@functools.cache
def _tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(tokenizer_file()))


def count_tokens(text):
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def team_report(reply):
    """The text after REPORT:, "(empty)" when the marker has nothing after it, or None."""
    if reply["stop_reason"] != "stop":
        return None
    report = extract_report(reply["final_text"])
    if report is None and REPORT_LINE.search(reply["final_text"]):
        return "(empty)"
    return report


def same_report(a, b):
    """Whether two reports say the same thing up to case, spacing, and markdown."""
    def norm(r):
        return re.sub(r"[\s*_`]+", "", r.lower())
    return a is not None and b is not None and norm(a) == norm(b)


def parse_asks(text, k):
    """Questions per store from ASK lines; a question to all stores goes to each of them."""
    asks = {}
    for target, store, question in ASK.findall(text or ""):
        for i in (range(1, k + 1) if not store else [int(store)] if 1 <= int(store) <= k else []):
            asks.setdefault(i, []).append(question)
    return asks


def shared_round(calls, prefix):
    """Charge a round's shared prompt prefix once: every call but the first gets it back."""
    for c in calls[1:]:
        c["shared_tokens"] = min(prefix, c["input_tokens"])


def team_v2_steps(problem, budget, seed, copies=2, leader_answers=True, ask=True, shared=True,
                  oracle=False):
    """A leader plans, copies workers follow its instruction on each store, a checker settles
    stores whose reports differ, a tree of agents merges, and the final agent may ask stores
    once before answering. oracle gives the workers the correct instruction instead."""
    k, form = len(problem["stores"]), problem["answer_format"]
    calls, thread = [], None
    if oracle:
        instruction = problem["oracle_instruction"]
    else:
        thread = [{"role": "system",
                   "content": LEADER_PROMPT if leader_answers else MERGEABLE_PLAN_PROMPT},
                  {"role": "user", "content": f"There are {problem['width']} stores with "
                                              f"{problem['rows']} rows each. One ledger looks like "
                                              f"this:\n{problem['stores'][0]}\n\n"
                                              f"Question: {problem['question']}"}]
        (reply,) = yield [{"messages": thread, "cap": budget // PLAN_SHARE, "seed": seed,
                           "job": "plan"}]
        calls.append({"stage": "planner", "messages": thread, **reply})
        instruction = reply["final_text"].strip() if reply["stop_reason"] == "stop" else ""
        if not instruction:
            status = "invalid_plan" if reply["stop_reason"] == "stop" else reply["stop_reason"]
            return finish(problem, budget, calls, None, status=status, failed_stage="planner")
        # Without C the reports go to a fresh reconstructor instead of this conversation.
        thread = thread + [{"role": "assistant", "content": instruction}] if leader_answers else None
    held = budget // RECONSTRUCT_SHARE + (budget // ASK_SHARE if ask else 0)
    pool = budget - spent(calls) - held
    # With two copies a fifth of the pool is kept for checkers; what they leave goes to merging.
    if copies > 1:
        pool = pool * 4 // 5
    prefix = count_tokens(TRACE_WORK_PROMPT + "\n\n" + instruction) if shared else 0
    cap = prefix + (pool - prefix) // (copies * k)

    requests = [{"messages": [{"role": "system", "content": TRACE_WORK_PROMPT},
                              {"role": "user", "content": f"{instruction}\n\n{store}"}],
                 "cap": cap, "seed": seed + i + 10000 * c}
                for c in range(copies) for i, store in enumerate(problem["stores"], start=1)]
    replies = yield requests
    copy = [[None] * copies for _ in range(k)]
    workers = []
    for n, (request, reply) in enumerate(zip(requests, replies)):
        c, i = divmod(n, k)
        report = team_report(reply)
        copy[i][c] = {"stage": "worker", "store": i + 1, "copy": c,
                      "messages": request["messages"], **reply,
                      "status": reply_status(reply, report), "report": report}
        workers.append(copy[i][c])
    if shared:
        shared_round(workers, prefix)
    calls += workers
    # A store with one usable report keeps it; one whose two reports differ goes to a checker.
    reports = [copy[i][0]["report"] or (copy[i][1]["report"] if copies > 1 else None)
               for i in range(k)]
    differ = [i for i in range(k) if copies > 1 and None not in (copy[i][0]["report"],
              copy[i][1]["report"]) and not same_report(copy[i][0]["report"], copy[i][1]["report"])]
    # A check charges at most a worker's allowance for turn one, and for turn two the turn-one
    # output, the reports, and another allowance; stores past what the budget allows keep copy A.
    allowance = cap - prefix
    affordable = max(0, budget - held - spent(calls)) // (3 * allowance + 300)
    checked = differ[:affordable]
    if checked:
        firsts = [{"messages": copy[i][0]["messages"], "cap": cap, "seed": seed + 20000 + i}
                  for i in checked]
        replies = yield firsts
        rechecks, turns = [], []
        for i, request, reply in zip(checked, firsts, replies):
            turns.append({"stage": "checker_first", "store": i + 1,
                          "messages": request["messages"], **reply,
                          "status": reply_status(reply, team_report(reply)),
                          "report": team_report(reply)})
            shown = "\n".join(f"Worker {'AB'[c]}: {copy[i][c]['report']}" for c in range(copies))
            messages = request["messages"] + [
                {"role": "assistant", "content": reply["final_text"]},
                {"role": "user", "content": RECONCILE_TURN.format(reports=shown)}]
            context = sum(count_tokens(m["content"]) for m in messages) + 8 * len(messages)
            rechecks.append({"messages": messages, "cap": context + allowance,
                             "seed": seed + 25000 + i})
        replies = yield rechecks
        for i, request, reply, first in zip(checked, rechecks, replies, turns):
            report = team_report(reply)
            turn = {"stage": "checker", "store": i + 1, "messages": request["messages"], **reply,
                    "status": reply_status(reply, report), "report": report}
            if shared:
                # Turn one repeats a worker's prompt, and turn two resends turn one.
                first["shared_tokens"] = min(prefix, first["input_tokens"])
                turn["shared_tokens"] = min(first["input_tokens"], turn["input_tokens"])
            # A checker that fails leaves the first copy's report, as one worker would have.
            reports[i] = report or reports[i]
            turns.append(turn)
        calls += turns

    def answer(items, left, final_seed):
        body = "\n\n".join(f"{label} report:\n{r or '(no report)'}" for label, r in items)
        directive = ("Combine them to answer the question. " + TRACE + " "
                     + (ASK_OPTION + " " if ask else "")
                     + "End your response with the final answer on its own line in the form " + form)
        if thread:
            messages = thread + [{"role": "user", "content": f"Here are the merged reports.\n\n"
                                                             f"{body}\n\n{directive}"}]
            job = "plan"
        else:
            system = TRACE_RECONSTRUCT_PROMPT.format(form=form)
            if ask:
                system = system.replace("End your response", ASK_OPTION + " End your response", 1)
            messages = team_messages(system, problem, instruction, items)
            job = "merge"
        (reply,) = yield [{"messages": messages, "cap": left, "seed": final_seed, "job": job}]
        text = reply["final_text"] if reply["stop_reason"] == "stop" else ""
        asks = parse_asks(text, k) if ask else {}
        prediction, _ = parse_answer(text, problem)
        calls.append({"stage": "reconstructor", "messages": messages, **reply,
                      "status": "asked" if asks else reply_status(reply, prediction),
                      "asked": sorted(asks)})
        if not asks:
            return prediction, reply_status(reply, prediction)

        targets = sorted(asks)
        left = (budget - spent(calls)) // 2
        cap = prefix + (left - prefix) // len(targets)
        requests = [{"messages": [{"role": "system", "content": TRACE_WORK_PROMPT},
                                  {"role": "user", "content":
                                   f"{instruction}\n\n{problem['stores'][i - 1]}\n\n"
                                   f"Your report was:\n{reports[i - 1] or '(no report)'}\n\n"
                                   "The team asks: " + " ".join(asks[i]) + "\nAnswer from your "
                                   "ledger, then write a line starting with REPORT: followed by "
                                   "your reply."}],
                     "cap": cap, "seed": seed + 30000 + i} for i in targets]
        replies = yield requests
        followups = []
        for i, request, reply in zip(targets, requests, replies):
            said = extract_report(reply["final_text"]) if reply["stop_reason"] == "stop" else None
            followups.append({"stage": "follow_up", "store": i, "messages": request["messages"],
                              **reply, "status": reply_status(reply, said), "report": said})
        if shared:
            shared_round(followups, prefix)
        calls.extend(followups)
        shown = "\n\n".join(f"Store {c['store']} replies:\n{c['report'] or '(no reply)'}"
                            for c in followups)
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "user", "content": f"{shown}\n\nNow answer the question; "
                                "you cannot ask again. " + TRACE + " End your response with the "
                                "final answer on its own line in the form " + form}]
        (reply,) = yield [{"messages": messages, "cap": budget - spent(calls),
                           "seed": final_seed + 1, "job": job}]
        prediction, _ = parse_answer(reply["final_text"], problem)
        calls.append({"stage": "reconstructor", "after_asking": True, "messages": messages, **reply,
                      "status": reply_status(reply, prediction)})
        return prediction, reply_status(reply, prediction)

    # With the correct instruction, mergers get the same prompt as the correct-plan reference.
    prediction, status = yield from merge_steps(
        problem, instruction, reports, budget, seed, calls, True,
        _TRACE_MERGE if oracle else (TRACE_RECONSTRUCT_PROMPT, MERGEABLE_MERGE_PROMPT),
        final=answer)
    asked = [c["asked"] for c in calls if c.get("asked")]
    fields = {**report_fields(calls), "instruction": instruction, "differ": len(differ),
              "asked": asked[0] if asked else []}
    if oracle:
        fields["code_merge_correct"] = merge_reports(problem, reports) == problem["answer"]
    if status != "answered":
        fields["status"] = status
    return finish(problem, budget, calls, prediction, **fields)


def with_jobs(steps, jobs):
    """Send requests tagged with a job (plan, merge, manager) to that job's model, if one is set."""
    replies = None
    while True:
        try:
            requests = steps.send(replies)
        except StopIteration as done:
            return done.value
        replies = yield [{**r, **jobs.get(r.get("job"), {})} for r in requests]


SOLVERS = {
    "single_agent": single_steps,
    "ensemble": ensemble_steps,
    "hierarchy_oracle": oracle_steps,
    "hierarchy_reconstruct": reconstruct_oracle_steps,
    "hierarchy": hierarchy_steps,
    "hierarchy_tree_reconstruct": functools.partial(reconstruct_oracle_steps, tree=True),
    "hierarchy_tree": functools.partial(hierarchy_steps, tree=True),
    "hierarchy_schedule": schedule_steps,
    "hierarchy_discover": discover_steps,
    "hierarchy_ceo": ceo_steps,
    "hierarchy_brief": functools.partial(hierarchy_steps, plan_prompt=BRIEF_PLAN_PROMPT),
    "hierarchy_brief_tree": functools.partial(hierarchy_steps, tree=True,
                                              plan_prompt=BRIEF_PLAN_PROMPT),
    "hierarchy_pilot": pilot_steps,
    "hierarchy_pilot_tree": functools.partial(pilot_steps, tree=True),
    "hierarchy_schema": schema_steps,
    "peers_schema": peer_steps,
    "hierarchy_oracle_rows": functools.partial(oracle_steps, work_prompt=ROW_WORK_PROMPT),
    "hierarchy_tree_rows": functools.partial(hierarchy_steps, tree=True,
                                             work_prompt=ROW_WORK_PROMPT),
    "hierarchy_schema_rows": functools.partial(schema_steps, work_prompt=SCHEMA_ROW_WORK_PROMPT),
    "peers_schema_rows": functools.partial(peer_steps, work_prompt=SCHEMA_ROW_WORK_PROMPT),
    # The row prompt helps sums but hurt a filter's per-store lists, so these keep the plain one.
    "hierarchy_protocol": functools.partial(schema_steps, reduce=True),
    "peers_protocol": functools.partial(peer_steps, reduce=True),
    "protocol_check": functools.partial(ladder_steps, check=True),
    "protocol_repair": functools.partial(ladder_steps, check=True, repair=True),
    "protocol_vote": functools.partial(ladder_steps, check=True, repair=True, vote=True),
    "hierarchy_oracle_checked": functools.partial(oracle_steps, work_prompt=CHECKED_WORK_PROMPT),
    "hierarchy_tree_checked": functools.partial(hierarchy_steps, tree=True,
                                                work_prompt=CHECKED_WORK_PROMPT),
    "protocol_check_checked": functools.partial(ladder_steps, check=True,
                                                work_prompt=SCHEMA_CHECKED_WORK_PROMPT),
    "protocol_vote_checked": functools.partial(ladder_steps, check=True, repair=True, vote=True,
                                               work_prompt=SCHEMA_CHECKED_WORK_PROMPT),
    "single_agent_min": functools.partial(single_steps, prompt=MIN_ANSWER_PROMPT),
    "ensemble_min": functools.partial(ensemble_steps, prompt=MIN_ANSWER_PROMPT),
    "hierarchy_oracle_min": functools.partial(oracle_steps, work_prompt=MIN_WORK_PROMPT),
    "hierarchy_min": functools.partial(hierarchy_steps, plan_prompt=MIN_PLAN_PROMPT,
                                       work_prompt=MIN_WORK_PROMPT,
                                       merge_prompts=(MIN_RECONSTRUCT_PROMPT, MIN_MERGE_PROMPT)),
    "hierarchy_tree_min": functools.partial(hierarchy_steps, tree=True, plan_prompt=MIN_PLAN_PROMPT,
                                            work_prompt=MIN_WORK_PROMPT,
                                            merge_prompts=(MIN_RECONSTRUCT_PROMPT,
                                                           MIN_MERGE_PROMPT)),
    "protocol_check_min": functools.partial(ladder_steps, check=True,
                                            work_prompt=MIN_SCHEMA_WORK_PROMPT,
                                            plan_prompt=MIN_PROTOCOL_PROMPT),
    "peers_protocol_min": functools.partial(peer_steps, reduce=True,
                                            work_prompt=MIN_SCHEMA_WORK_PROMPT,
                                            propose_prompt=MIN_PEER_PROTOCOL_PROMPT),
    "hierarchy_reconstruct_min": functools.partial(
        reconstruct_oracle_steps, work_prompt=MIN_WORK_PROMPT,
        merge_prompts=(MIN_RECONSTRUCT_PROMPT, MIN_MERGE_PROMPT)),
    "hierarchy_tree_reconstruct_min": functools.partial(
        reconstruct_oracle_steps, tree=True, work_prompt=MIN_WORK_PROMPT,
        merge_prompts=(MIN_RECONSTRUCT_PROMPT, MIN_MERGE_PROMPT)),
    "hierarchy_json_min": json_steps,
    "hierarchy_json_tree_min": functools.partial(json_steps, tree=True),
    "peers_tree_min": peer_prose_steps,
}
SOLVERS.update({
    "tree_backward": functools.partial(rehearse_steps, backward=True, rehearse=False),
    "tree_rehearse": rehearse_steps,
    "tree_backward_rehearse": functools.partial(rehearse_steps, backward=True),
    "tree_mergeable": functools.partial(
        rehearse_steps, rehearse=False, plan_prompt=MERGEABLE_PLAN_PROMPT,
        merge_prompts=(TRACE_RECONSTRUCT_PROMPT, MERGEABLE_MERGE_PROMPT)),
    "single_agent_trace": functools.partial(single_steps, prompt=TRACE_ANSWER_PROMPT),
    "ensemble_trace": functools.partial(ensemble_steps, prompt=TRACE_ANSWER_PROMPT),
    "hierarchy_reconstruct_trace": functools.partial(
        reconstruct_oracle_steps, work_prompt=TRACE_WORK_PROMPT, merge_prompts=_TRACE_MERGE),
    "hierarchy_tree_reconstruct_trace": functools.partial(
        reconstruct_oracle_steps, tree=True, work_prompt=TRACE_WORK_PROMPT,
        merge_prompts=_TRACE_MERGE),
    "hierarchy_trace": functools.partial(hierarchy_steps, plan_prompt=MIN_PLAN_PROMPT,
                                         work_prompt=TRACE_WORK_PROMPT, merge_prompts=_TRACE_MERGE),
    "hierarchy_tree_trace": functools.partial(hierarchy_steps, tree=True,
                                              plan_prompt=MIN_PLAN_PROMPT,
                                              work_prompt=TRACE_WORK_PROMPT,
                                              merge_prompts=_TRACE_MERGE),
    "hierarchy_json_trace": functools.partial(json_steps, work_prompt=TRACE_JSON_WORK_PROMPT,
                                              merge_prompts=_TRACE_MERGE),
    "hierarchy_json_tree_trace": functools.partial(json_steps, tree=True,
                                                   work_prompt=TRACE_JSON_WORK_PROMPT,
                                                   merge_prompts=_TRACE_MERGE),
    "peers_tree_trace": functools.partial(peer_prose_steps, work_prompt=TRACE_WORK_PROMPT,
                                          merge_prompts=_TRACE_MERGE),
    # The further-processing rule for the leader only: asking middle mergers to keep the inputs'
    # form made them pass per-store lists up instead of partial sums, which broke totals.
    "tree_leader_rule": functools.partial(hierarchy_steps, tree=True,
                                          plan_prompt=MERGEABLE_PLAN_PROMPT,
                                          work_prompt=TRACE_WORK_PROMPT, merge_prompts=_TRACE_MERGE),
    "hierarchy_tree2_reconstruct_trace": functools.partial(
        reconstruct_oracle_steps, tree=True, work_prompt=TRACE_WORK_PROMPT,
        merge_prompts=_TRACE_MERGE, fan_in=2),
    "hierarchy_tree2_trace": functools.partial(hierarchy_steps, tree=True, fan_in=2,
                                               plan_prompt=MIN_PLAN_PROMPT,
                                               work_prompt=TRACE_WORK_PROMPT,
                                               merge_prompts=_TRACE_MERGE),
    "tree_steps": functools.partial(hierarchy_steps, tree=True, plan_prompt=STEPS_PLAN_PROMPT,
                                    work_prompt=TRACE_WORK_PROMPT, merge_prompts=_TRACE_MERGE),
    "tree_mergeable_steps": functools.partial(
        hierarchy_steps, tree=True, plan_prompt=MERGEABLE_STEPS_PLAN_PROMPT,
        work_prompt=TRACE_WORK_PROMPT, merge_prompts=(TRACE_RECONSTRUCT_PROMPT,
                                                      MERGEABLE_MERGE_PROMPT)),
    "hierarchy_ceo_trace": functools.partial(
        ceo_steps, manager_plan_prompt=TRACE_MANAGER_PLAN_PROMPT, work_prompt=TRACE_WORK_PROMPT,
        manager_merge_prompt=TRACE_MANAGER_MERGE_PROMPT, ceo_merge_prompt=TRACE_CEO_MERGE_PROMPT),
    "team_v2": team_v2_steps,
    "team_v2_noR": functools.partial(team_v2_steps, copies=1),
    "team_v2_noC": functools.partial(team_v2_steps, leader_answers=False),
    "team_v2_noF": functools.partial(team_v2_steps, ask=False),
    "team_v2_noQ": functools.partial(team_v2_steps, shared=False),
    "reconstruct_R": functools.partial(team_v2_steps, oracle=True, ask=False),
})


def read_problems(path):
    problems = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not all(key in record for key in (
                "group_id", "question_type", "stores", "targets", "answer", "oracle_instruction")):
            raise ValueError(f"{path}:{line_no}: expected a record from generate_ledger.py")
        problems.append(record)
    if not problems:
        raise ValueError(f"{path}: no problems to run")
    return problems


def problem_key(record):
    return record["width"], record["group_id"], record["question_type"], record.get("depth")


def print_summary(results, path):
    cells = {}
    for r in results:
        cells.setdefault((r["width"], r.get("depth", -1), r["question_type"]), []).append(r)
    for (width, depth, kind), rows in sorted(cells.items()):
        n = len(rows)
        where = f"{width} stores" + (f" depth {depth}" if depth >= 0 else "")
        print(f"{where}, {kind}: {sum(r['correct'] for r in rows)}/{n} correct, "
              f"target accuracy {sum(r['target_accuracy'] for r in rows) / n:.2f}, "
              f"{sum(r['total_tokens'] for r in rows) / n:.0f} tokens, "
              f"{sum(r['critical_output_tokens'] for r in rows) / n:.0f} critical output tokens")
    print(f"Saved {len(results)} results to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problems", type=Path, help="JSONL file from generate_ledger.py")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="logs go to OUT_DIR/<model name>/b<budget>/<system>.jsonl")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--budgets", nargs="+", type=int, default=[8000],
                        help="total tokens per problem, one run per budget")
    parser.add_argument("--seed", type=int, default=42, help="starting sampling seed for each problem")
    parser.add_argument("--model", default="google/gemma-3-4b-it", help="OpenRouter model ID")
    parser.add_argument("--provider", default="deepinfra/bf16",
                        help="OpenRouter endpoint slug; requests never fall back to another")
    parser.add_argument("--concurrency", type=int, default=32, help="simultaneous API requests")
    parser.add_argument("--problem-threads", type=int, default=8, help="problems solved at once")
    for job, who in (("plan", "planners, including the CEO"),
                     ("merge", "reconstructors, mergers, and the CEO's merge"),
                     ("manager", "hierarchy_ceo managers")):
        parser.add_argument(f"--{job}-model", help=f"OpenRouter model ID for {who}")
        parser.add_argument(f"--{job}-provider", help=f"endpoint slug for --{job}-model")
    parser.add_argument("--resume", action="store_true",
                        help="continue existing logs, skipping finished problems")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY")
    if args.concurrency < 1 or args.problem_threads < 1:
        parser.error("--concurrency and --problem-threads must be positive")
    try:
        problems = read_problems(args.problems)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    # The linked store's total is read from the oracle report format, which a planner may not use.
    planned = {"hierarchy", "hierarchy_tree", "hierarchy_ceo", "hierarchy_brief",
               "hierarchy_brief_tree", "hierarchy_pilot", "hierarchy_pilot_tree",
               "hierarchy_schema", "peers_schema", "hierarchy_tree_rows",
               "hierarchy_schema_rows", "peers_schema_rows", "hierarchy_protocol",
               "peers_protocol", "protocol_check", "protocol_repair",
               "protocol_vote", "hierarchy_tree_checked", "protocol_check_checked",
               "protocol_vote_checked", "hierarchy_min", "hierarchy_tree_min",
               "protocol_check_min", "peers_protocol_min", "hierarchy_json_min",
               "hierarchy_json_tree_min", "peers_tree_min", "hierarchy_trace",
               "hierarchy_tree_trace", "hierarchy_json_trace", "hierarchy_json_tree_trace",
               "peers_tree_trace", "tree_backward", "tree_rehearse",
               "tree_backward_rehearse", "tree_mergeable", "tree_leader_rule",
               "hierarchy_tree2_trace", "hierarchy_ceo_trace", "tree_steps",
               "tree_mergeable_steps", "team_v2", "team_v2_noR", "team_v2_noC",
               "team_v2_noF", "team_v2_noQ", "reconstruct_R"} & set(args.systems)
    if planned and any(p.get("links") for p in problems):
        parser.error(f"{', '.join(sorted(planned))} cannot run problems with linked rows")

    jobs = {}
    for job in ("plan", "merge", "manager"):
        model, provider = getattr(args, f"{job}_model"), getattr(args, f"{job}_provider")
        if provider and not model:
            parser.error(f"--{job}-provider needs --{job}-model")
        if model:
            jobs[job] = {"model": model, "provider": provider or args.provider}
    # Runs with other models for some jobs get their own directory, named after those models.
    run_name = args.model.split("/")[-1] + "".join(
        f"_{job}-{jobs[job]['model'].split('/')[-1]}" for job in sorted(jobs))

    chat = OpenRouterChat(args.model, args.provider, key, tokenizer_file(), args.concurrency)
    lock = threading.Lock()
    for budget in args.budgets:
        for system in args.systems:
            path = args.out_dir / run_name / f"b{budget}" / f"{system}.jsonl"
            settings = {"model": args.model, "provider": args.provider, "budget": budget,
                        "seed": args.seed, "backend": "openrouter", "sampling": SAMPLING}
            if jobs:
                settings["jobs"] = jobs
            try:
                finished = resume_log(path, settings, args.resume, key=problem_key)
            except ValueError as error:
                parser.error(str(error))
            path.parent.mkdir(parents=True, exist_ok=True)
            remaining = [p for p in problems if problem_key(p) not in finished]
            print(f"=== {system}, budget {budget}, {len(remaining)} problems", flush=True)
            results = []
            with ThreadPoolExecutor(args.problem_threads) as pool:
                futures = [pool.submit(run_problem,
                                       with_jobs(SOLVERS[system](p, budget, args.seed), jobs), chat)
                           for p in remaining]
                for future in as_completed(futures):
                    result = {**future.result(), **settings}
                    with lock:
                        with path.open("a", encoding="utf-8") as log:
                            print(json.dumps(result), file=log)
                    results.append(result)
                    depth = f" depth {result['depth']}" if "depth" in result else ""
                    print(f"{result['width']} stores{depth} group {result['group_id']} "
                          f"{result['question_type']}: {result['status']}, "
                          f"{result['total_tokens']} tokens, {result['critical_seconds']}s",
                          flush=True)
            if results:
                print_summary(results, path)


if __name__ == "__main__":
    main()
