"""Run a counterbalanced store-ledger benchmark. Results are checkpointed in SQLite."""
import hashlib
import itertools
import json
import os
import random
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path.home() / 'small-multi-agents'
sys.path.insert(0, str(SOURCE))
from generate_ledger import generate_ledger_problems
from run_ledger import TRACE, TRACE_ANSWER_PROMPT, answer_messages, parse_answer

SEED = 6283921
GROUPS = 24
KINDS = ('total', 'average', 'customer_totals')
SYSTEMS = ('solo12', 'solo27', 'team2', 'team4', 'team8')
CAPS = (96, 384, 1536, 6144)
SETTINGS = tuple(itertools.product(SYSTEMS, CAPS))
RATES = {4: (.05, .10), 12: (.05, .15), 27: (.08, .16)}
SPEND_LIMIT = 4.0
DATABASE = HERE / 'results.sqlite3'
LOCK = threading.Lock()


def problems():
    return list(generate_ledger_problems(GROUPS, SEED, 8, 8, 8, 9, KINDS))


def connect():
    db = sqlite3.connect(DATABASE, timeout=30)
    db.execute('PRAGMA busy_timeout=30000')
    return db


def initialize(cases):
    # Freeze data and the scoring/prompt code so a resumed job cannot silently mix protocols.
    fingerprint = hashlib.sha256(json.dumps(cases, sort_keys=True).encode())
    for f in (Path(__file__), SOURCE/'run_ledger.py', SOURCE/'generate_ledger.py'):
        fingerprint.update(f.read_bytes())
    with closing(connect()) as db, db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT PRIMARY KEY)')
        old = db.execute('SELECT fingerprint FROM metadata').fetchone()
        if old and old[0] != fingerprint.hexdigest():
            raise RuntimeError('Input or runner changed since this cohort started.')
        db.execute('INSERT OR IGNORE INTO metadata VALUES (?)', (fingerprint.hexdigest(),))
        db.execute('CREATE TABLE IF NOT EXISTS charges (id INTEGER PRIMARY KEY, usd REAL, final INTEGER)')
        db.execute('''CREATE TABLE IF NOT EXISTS runs (gid INTEGER, kind TEXT, system TEXT, cap INTEGER,
                   accuracy REAL, usd REAL, seconds REAL, raw TEXT, PRIMARY KEY(gid,kind,system,cap))''')


def chat(key, size, messages, limit, seed):
    endpoint = 'deepinfra/fp8' if size == 27 else 'deepinfra/bf16'
    pin, pout = RATES[size]
    model = f'google/gemma-3-{size}b-it'
    body = dict(model=model, messages=messages, seed=seed, temperature=1, top_p=.95, top_k=64,
                max_tokens=limit, provider=dict(order=[endpoint], allow_fallbacks=False,
                require_parameters=True, max_price=dict(prompt=pin+.0001, completion=pout+.0001)))
    request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
        data=json.dumps(body).encode(), headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    # Reserve each attempt before sending. Leave the reserve in place if billing is unknown.
    reserve = ((len(json.dumps(messages, ensure_ascii=False).encode())+512)*pin + (limit+256)*pout)/1e6
    for attempt in range(5):
        with LOCK, closing(connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            spent = db.execute('SELECT coalesce(sum(usd),0) FROM charges').fetchone()[0]
            if spent + reserve > SPEND_LIMIT:
                raise RuntimeError('Experiment reached its US dollar spending cap.')
            charge_id = db.execute('INSERT INTO charges (usd,final) VALUES (?,0)', (reserve,)).lastrowid
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            if 'error' in result:
                raise RuntimeError('OpenRouter response error: '+str(result['error'].get('code')))
            usage = result['usage']
            cost = float(usage['cost'])
            choice = result['choices'][0]
            if cost < 0 or result.get('provider','').lower() != 'deepinfra' or result['model'] != model:
                raise RuntimeError('Unexpected provider, model, or billing result.')
            with LOCK, closing(connect()) as db, db:
                db.execute('UPDATE charges SET usd=?, final=1 WHERE id=?', (cost,charge_id))
            return dict(text=choice['message'].get('content') or '', finish=choice['finish_reason'],
                        input=usage['prompt_tokens'], output=usage['completion_tokens'], usd=cost,
                        id=result['id'], provider=result['provider'], model=model)
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f'OpenRouter returned HTTP {exc.code} for {model}') from None
            delay = exc.headers.get('Retry-After','')
            time.sleep(min(60,max(2**attempt, int(delay) if delay.isdigit() else 0)))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def run_case(key, pool, p, system, cap):
    group, kind = p['group_id'], p['question_type']
    seed = SEED + 64*group + 16*KINDS.index(kind)
    start = time.monotonic()
    if system.startswith('solo'):
        replies = [chat(key,int(system[4:]),answer_messages(p,TRACE_ANSWER_PROMPT),cap,seed)]
    else:
        width = int(system[4:])
        worker_cap = (cap*3//4)//width
        report_prompt = ('You are one worker on a team answering the question below. You see only '
            'your share of the stores. Send the colleague who will answer a self-contained report '
            'of the information they need. '+TRACE)
        def worker(i):
            n = len(p['stores'])//width
            chunk = '\n\n'.join(p['stores'][i*n:(i+1)*n])
            messages = [dict(role='system',content=report_prompt),
                        dict(role='user',content=p['question']+'\n\n'+chunk)]
            return chat(key,4,messages,worker_cap,seed+i)
        replies = list(pool.map(worker,range(width)))
        reports = '\n\n'.join(f'Worker {i+1} report:\n'+r['text'] for i,r in enumerate(replies))
        messages = [dict(role='system',content=('Combine the worker reports to answer the question. '
                    + TRACE_ANSWER_PROMPT.format(form=p['answer_format']))),
                    dict(role='user', content=p['question']+'\n\n'+reports)]
        replies.append(chat(key,4,messages,cap-worker_cap*width,seed+12))
    seconds = time.monotonic()-start
    prediction, _ = parse_answer(replies[-1]['text'],p)
    correct = sum(v==t for v,t in zip(prediction or [],p['answer']))
    return (group,kind,system,cap,correct/len(p['answer']),sum(r['usd'] for r in replies),
            seconds,json.dumps(dict(prediction=prediction,answer=p['answer'],calls=replies)))


def main():
    import fcntl
    lease = (HERE/'.runner.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
    cases = problems()
    initialize(cases)
    key = os.environ.get('OPENROUTER_API_KEY') or subprocess.check_output(
        ['/usr/bin/security','find-generic-password','-s','OpenRouter','-w'],text=True).strip()
    with closing(connect()) as db, ThreadPoolExecutor(max_workers=8) as pool:
        done = set(db.execute('SELECT gid,kind,system,cap FROM runs'))
        print(f'Resuming at {len(done)} / {len(cases)*len(SETTINGS)} scored runs.',flush=True)
        for group, group_cases in itertools.groupby(cases,key=lambda p:p['group_id']):
            jobs = list(itertools.product(group_cases,SETTINGS))
            random.Random(SEED+group).shuffle(jobs)
            for p,(system,cap) in jobs:
                identity = (group,p['question_type'],system,cap)
                if identity in done:
                    continue
                result = run_case(key,pool,p,system,cap)
                with db:
                    db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)', result)
                done.add(identity)
                if len(done) <= 3 or len(done)%20 == 0:
                    print(f'{len(done)} / {len(cases)*len(SETTINGS)} scored. '
                          f'Last: {identity}, {result[6]:.1f}s.',flush=True)
            if group in (3,6,12,18,GROUPS):
                from report import render_new
                render_new(db, group)
        print('Completed the store-ledger experiment and wrote the final figure.',flush=True)


if __name__ == '__main__':
    main()
