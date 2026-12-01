"""Run the paired eight- and sixteen-store Gemma experiment, including resumable raw data."""
import csv
import datetime as dt
import fcntl
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import queue
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

HERE = Path(__file__).resolve().parent
SOURCE = Path.home() / 'small-multi-agents'
sys.path.insert(0, str(SOURCE))
from generate_ledger import generate_ledger_problems
from run_ledger import TRACE, TRACE_ANSWER_PROMPT, answer_messages, parse_answer

STORES = (8, 16)
WIDTHS = (2, 4, 8, 16)
CAPS = (96, 384, 1536, 6144)
KINDS = ('total', 'average', 'customer_totals')
SEED = 6283973
GROUPS = 24
SPEND_LIMIT = 3.99
# Full API ID, pinned provider route, maximum USD / million input and output tokens.
MODELS = {
    'worker': ('google/gemma-3-4b-it', 'deepinfra/bf16', .05, .10),
    'solo12': ('google/gemma-3-12b-it', 'deepinfra/bf16', .05, .15),
    'solo27': ('google/gemma-3-27b-it', 'deepinfra/fp8', .08, .16),
    'solo26': ('google/gemma-4-26b-a4b-it', 'deepinfra/fp8', .07, .34),
    'solo31': ('google/gemma-4-31b-it', 'deepinfra/fp8', .20, .40),
}
SOLOS = tuple(k for k in MODELS if k!='worker')
SYSTEMS = (*SOLOS, *(f'team{w}' for w in WIDTHS))
TOTAL = GROUPS*len(STORES)*len(KINDS)*len(SYSTEMS)*len(CAPS)
DB = HERE/'results.sqlite3'
LOCK = threading.Lock()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')


def corpus():
    cases = {}
    for stores in STORES:
        for p in generate_ledger_problems(GROUPS, SEED+stores, stores, 8, 8, 9, KINDS):
            cases[f"{stores}-{p['group_id']}-{p['question_type']}"] = p
    return cases


def shards(p, width):
    ledger = []
    for store in p['stores']:
        heading, *rows = store.splitlines()
        ledger.extend((heading, row) for row in rows)
    n, remainder = divmod(len(ledger), width)
    assert n and remainder==0
    parts = []
    for start in range(0,len(ledger),n):
        lines = []
        for heading, group in itertools.groupby(ledger[start:start+n], key=lambda pair:pair[0]):
            lines.append(heading)
            lines.extend(row for _,row in group)
        parts.append('\n'.join(lines))
    return parts


def connect():
    return sqlite3.connect(DB,timeout=60)


def setup(cases):
    with closing(connect()) as db, db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript('''
          CREATE TABLE IF NOT EXISTS metadata (protocol TEXT PRIMARY KEY);
          CREATE TABLE IF NOT EXISTS cases (qid TEXT PRIMARY KEY,stores INT,gid INT,kind TEXT,data TEXT);
          CREATE TABLE IF NOT EXISTS trials (qid TEXT,system TEXT,cap INT,accuracy REAL,usd REAL,
            seconds REAL,started TEXT,prediction TEXT,call_ids TEXT,input_tokens INT,output_tokens INT,
            PRIMARY KEY (qid,system,cap));
          CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY,qid TEXT,system TEXT,cap INT,role TEXT,
            idx INT,began TEXT,reserved REAL,usd REAL,seconds REAL,request TEXT,response TEXT,status TEXT);
          CREATE INDEX IF NOT EXISTS charges_by_cost ON calls(usd,reserved);
        ''')
        frozen = hashlib.sha256(json.dumps(cases,sort_keys=True).encode())
        for src in (Path(__file__),SOURCE/'run_ledger.py',SOURCE/'generate_ledger.py'):
            frozen.update(src.read_bytes())
        h = frozen.hexdigest()
        prior=db.execute('SELECT protocol FROM metadata').fetchone()
        if prior and prior[0]!=h:
            # Both archived runners use the same prompts, prices, caps and scoring.
            legacy = {
                'experiment-v1.py':'6b069f019d6845362e9d6a28d2cdb4c0138b51e1a4b8a7e963b071c42773da82',
                'experiment-v2.py':'92b5c3fdced393aedd93c42df0f922666a66698719970c41f71dee922c7c575f',
            }
            for filename,digest in legacy.items():
                original=HERE/filename
                if not original.exists() or hashlib.sha256(original.read_bytes()).hexdigest()!=digest:
                    continue
                before=hashlib.sha256(json.dumps(cases,sort_keys=True).encode())
                for src in (original,SOURCE/'run_ledger.py',SOURCE/'generate_ledger.py'):
                    before.update(src.read_bytes())
                if before.hexdigest()==prior[0]:
                    break
            else:
                raise RuntimeError('Resume requires the original protocol.')
            db.execute('CREATE TABLE IF NOT EXISTS runtime_revisions (previous TEXT, replacement TEXT, changed TEXT)')
            db.execute('INSERT INTO runtime_revisions VALUES (?,?,?)',(prior[0],h,utc()))
            db.execute('UPDATE metadata SET protocol=? WHERE protocol=?',(h,prior[0]))
            db.execute("UPDATE calls SET usd=0 WHERE status='error 429' AND usd IS NULL")
        db.execute('INSERT OR IGNORE INTO metadata VALUES (?)',(h,))
        db.executemany('INSERT OR IGNORE INTO cases VALUES (?,?,?,?,?)',
            [(k,p['width'],p['group_id'],p['question_type'],json.dumps(p)) for k,p in cases.items()])


def request_call(key, jid, role, idx, model_key, messages, limit, seed):
    model,route,pin,pout = MODELS[model_key]
    body = dict(model=model,messages=messages,temperature=1,top_k=64,top_p=.95,
                max_tokens=limit,seed=seed,provider=dict(order=[route],allow_fallbacks=False,
                require_parameters=True,max_price=dict(prompt=pin+.00001,completion=pout+.00001)))
    if model.startswith('google/gemma-4-'):
        body['reasoning']={'effort':'none'}
    data = json.dumps(body)
    request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
        data=data.encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    reserve=((len(data.encode())+512)*pin+(limit+256)*pout)/1e6
    attempt=0
    while True:
        with LOCK, closing(connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            used=db.execute('SELECT coalesce(sum(coalesce(usd,reserved)),0) FROM calls').fetchone()[0]
            if used+reserve>SPEND_LIMIT:
                raise RuntimeError('Reached experiment spending cap.')
            call_id=db.execute('''INSERT INTO calls(qid,system,cap,role,idx,began,reserved,request,status)
               VALUES (?,?,?,?,?,?,?,?,?)''',(*jid,role,idx,utc(),reserve,data,'pending')).lastrowid
        start=time.monotonic()
        try:
            with urllib.request.urlopen(request,timeout=150) as reply:
                result=json.load(reply)
            if 'error' in result:
                err=result['error']
                raise urllib.error.HTTPError(request.full_url,int(err.get('code',502)),str(err.get('message',''))[:220],{},None)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            code=getattr(err,'code',0)
            detail=(err.read(700).decode(errors='replace') if getattr(err,'fp',None) else str(err))
            with LOCK, closing(connect()) as db, db:
                db.execute('UPDATE calls SET status=?,seconds=?,usd=?,response=? WHERE id=?',
                           (f'error {code}',time.monotonic()-start,0 if code==429 else None,detail,call_id))
            if code not in (0,408,429) and not 500 <= code < 600:
                raise RuntimeError(f'{model} request failed ({code}): {detail}') from None
            attempt+=1
            headers=getattr(err,'headers',None) or {}
            after=headers.get('Retry-After','')
            delay=max(min(120,2**min(attempt,7)),int(after) if after.isdigit() else 0)
            if attempt==1 or attempt%10==0:
                print(f'{utc()}  {model} HTTP {code}; retrying in {delay}s.',flush=True)
            time.sleep(delay)
            continue
        elapsed=time.monotonic()-start
        usage=result['usage']
        cost=float(usage['cost'])
        with LOCK, closing(connect()) as db, db:
            db.execute('UPDATE calls SET status=?,seconds=?,usd=?,response=? WHERE id=?',
                       ('complete',elapsed,cost,json.dumps(result),call_id))
        if cost<0 or result.get('provider','').lower()!='deepinfra' or result['model']!=model:
            raise RuntimeError('Unexpected billing, provider or model in response.')
        choice=result['choices'][0]
        return dict(id=call_id,text=choice['message'].get('content') or '',usd=cost,
                    input=usage['prompt_tokens'],output=usage['completion_tokens'])


def run_trial(key,workers,jid,p):
    qid,system,cap=jid
    seed=SEED+128*p['group_id']+32*KINDS.index(p['question_type'])+4096*p['width']
    began=utc()
    start=time.monotonic()
    if system in SOLOS:
        replies=[request_call(key,jid,'solo',0,system,answer_messages(p,TRACE_ANSWER_PROMPT),cap,seed)]
    else:
        width=int(system[4:])
        worker_cap=(3*cap//4)//width
        def run_worker(item):
            i,part=item
            prompt=('You are one worker on a team answering the question below. You see only '
                    'your share of the store transactions. Send the colleague who will answer a '
                    'self-contained report of the information they need. '+TRACE)
            messages=[dict(role='system',content=prompt),
                      dict(role='user',content=p['question']+'\n\n'+part)]
            return request_call(key,jid,'worker',i+1,'worker',messages,worker_cap,seed+i)
        replies=list(workers.map(run_worker,enumerate(shards(p,width))))
        reports='\n\n'.join(f"Worker {i+1} report:\n{r['text']}" for i,r in enumerate(replies))
        messages=[dict(role='system',content='Combine the worker reports to answer the question. '+
                       TRACE_ANSWER_PROMPT.format(form=p['answer_format'])),
                  dict(role='user',content=p['question']+'\n\n'+reports)]
        replies.append(request_call(key,jid,'merger',0,'worker',messages,cap-width*worker_cap,seed+20))
    elapsed=time.monotonic()-start
    prediction,_=parse_answer(replies[-1]['text'],p)
    score=sum(a==b for a,b in zip(prediction or [],p['answer']))/len(p['answer'])
    row=(*jid,score,sum(r['usd'] for r in replies),elapsed,began,json.dumps(prediction),
         json.dumps([r['id'] for r in replies]),sum(r['input'] for r in replies),
         sum(r['output'] for r in replies))
    with LOCK, closing(connect()) as db,db:
        db.execute('INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?,?,?)',row)
        completed=db.execute('SELECT count(*) FROM trials').fetchone()[0]
    if completed<=5 or completed%30==0:
        print(f'{utc()}  {completed}/{TOTAL} saved. {system} on {qid}, cap {cap}.',flush=True)


def export(db,group):
    cur=db.execute('''SELECT t.qid,c.stores,c.gid,c.kind,t.system,t.cap,t.accuracy,t.usd,t.seconds,
                      t.started,t.prediction,t.input_tokens,t.output_tokens,t.call_ids FROM trials t
                      JOIN cases c USING(qid) ORDER BY c.gid,c.stores,c.kind,t.system,t.cap''')
    tmp=HERE/'trials.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow([x[0] for x in cur.description])
        w.writerows(cur)
    tmp.replace(HERE/'trials.csv')
    target=HERE/f'group-{group:02d}-traces.jsonl.gz'
    if target.exists():
        return
    with gzip.open(target.with_suffix('.tmp'),'wt') as out:
        db.row_factory=sqlite3.Row
        try:
            for t in db.execute('SELECT t.*,c.data FROM trials t JOIN cases c USING(qid) WHERE c.gid=?',(group,)):
                result=dict(t)
                result['question']=json.loads(result.pop('data'))
                result['prediction']=json.loads(result['prediction'])
                ids=json.loads(result.pop('call_ids'))
                calls=[]
                for i in ids:
                    call=dict(db.execute('SELECT * FROM calls WHERE id=?',(i,)).fetchone())
                    call['request']=json.loads(call['request'])
                    call['response']=json.loads(call['response'])
                    calls.append(call)
                result['calls']=calls
                out.write(json.dumps(result)+'\n')
        finally:
            db.row_factory=None
    target.with_suffix('.tmp').replace(target)


def main():
    lease=(HERE/'.active.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cases=corpus()
    setup(cases)
    key=os.getenv('OPENROUTER_API_KEY') or subprocess.check_output(
        ['/usr/bin/security','find-generic-password','-s','OpenRouter','-w'],text=True).strip()
    with closing(connect()) as db, ThreadPoolExecutor(5) as lanes, ThreadPoolExecutor(16) as workers:
        done=set(db.execute('SELECT qid,system,cap FROM trials'))
        print(f'{utc()}  Starting at {len(done)}/{TOTAL}; billing ceiling ${SPEND_LIMIT}.',flush=True)
        events=queue.Queue()
        schedule={model:[] for model in MODELS}
        for group in range(1,GROUPS+1):
            jobs=[(qid,s,b) for qid,p in cases.items() if p['group_id']==group
                  for s,b in itertools.product(SYSTEMS,CAPS) if (qid,s,b) not in done]
            random.Random(SEED+group).shuffle(jobs)
            for model in MODELS:
                selected=[j for j in jobs if (j[1] if j[1] in SOLOS else 'worker')==model]
                if group==1 and model in ('solo31','solo26'):
                    selected.sort(key=lambda j:j!=('8-1-total',model,1536))
                if group==1 and model=='worker':
                    selected.sort(key=lambda j:j!=('8-1-total','team16',1536))
                schedule[model].append(selected)

        def lane(model):
            try:
                for group,jobs in enumerate(schedule[model],1):
                    for jid in jobs:
                        run_trial(key,workers,jid,cases[jid[0]])
                    events.put((model,group))
            finally:
                events.put((model,None))

        # Independent model queues keep collecting data through a provider outage.
        # Publish comparisons only when each model has finished the same questions.
        futures={model:lanes.submit(lane,model) for model in MODELS}
        through=dict.fromkeys(MODELS,0)
        finished=published=0
        while finished<len(futures):
            model,group=events.get()
            if group is None:
                finished+=1
                error=futures[model].exception()
                if error:
                    print(f'{utc()}  {model} stopped: {error}',flush=True)
                continue
            through[model]=group
            while published<min(through.values()):
                published+=1
                export(db,published)
                from full_report import render
                render(db,published,HERE)
                print(f'{utc()}  Cohort {published}/{GROUPS} complete. Exported trials, traces and chart.',flush=True)
        for f in futures.values():
            f.result()
        print(f'{utc()}  Finished all {TOTAL} trials.',flush=True)


if __name__=='__main__':
    main()
