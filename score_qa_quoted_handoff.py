"""Score the quoted handoff and compare its answers with both frozen baselines."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from statistics import mean

from run_qa_handoff import GEMMA, digest
from run_qa_quoted_handoff import BASELINE, DEST, HANDOFF
from run_qa_replication import MODELS, SEEDS, LIMITS_TO_TEST, TOTAL, WINDOW
from score_qa_length import holm
from score_qa_replication import cluster_test, interval, observations

BASE_METHODS = ("split", "sequential")


def quote_check(report, case, group):
    """Conservative literal quote check. Only labeled fields count."""
    plain = report.replace("**", "")
    fields = list(re.finditer(r"^\s*(?:[-*]\s+)?(Clue|Quote|Passage ID|Open question)\s*:\s*", plain, re.I|re.M))
    values = {field[1].lower(): plain[field.end():fields[i+1].start() if i+1<len(fields) else len(plain)].strip()
              for i,field in enumerate(fields)}
    full = all(values.get(k) for k in ("clue","quote","passage id","open question"))
    if not full:
        return False, False
    ids = set(re.findall(r"\bD\d{2}\b", values["passage id"], re.I))
    def clean(s):
        return " ".join(s.translate(str.maketrans({"“":'"',"”":'"',"’":"'","‘":"'"})).split())
    quote = clean(values["quote"]).strip('"').strip()
    matched = any(quote in clean(case["documents"][d]["text"]) for d in group if d in {x.upper() for x in ids})
    return True, bool(quote) and matched


def audit(records, cases, baseline):
    expected={(q,m,z) for q in cases for m in MODELS for z in SEEDS}
    assert len(records)==len(expected)==360 and {(r["id"],r["model"],r["seed"]) for r in records}==expected
    generation_ids=set()
    cost=0.0
    stats=Counter()
    for r in records:
        name=f"{r['model'].split('/')[1]}--{r['seed']}--{r['id']}.json"
        orig=baseline/"runs"/name
        assert r["settings"]["baseline_run"]==digest(orig)
        old=json.loads(orig.read_text())
        assert all(r["settings"][key]==v for key,v in old["settings"].items())
        assert r["settings"]["handoff"]==HANDOFF
        assert r["settings"]["intervention_code"]==digest(Path(__file__).with_name("run_qa_quoted_handoff.py"))
        plans=set(r["reused_plans"])
        assert plans=={s["trace"][0]["signature"] for s in old["scenarios"] if s["method"]=="split"}
        for sig in plans:
            assert r["calls"][sig]==old["calls"][sig]
        assert len(r["scenarios"])==2 and {s['limit'] for s in r['scenarios']}==set(LIMITS_TO_TEST)
        case=cases[r['id']]
        controls=case["layouts"]["split"]
        first=next(i for i,g in enumerate(controls) if case["support"][0] in g)
        assert case["support"][1] in controls[1-first] and all(len(g)==10 for g in controls)
        used=set()
        for s in r["scenarios"]:
            assert s['method']=='quoted'
            assert [e['stage'] for e in s['trace']]==['plan',f'reader_{first}',f'reader_{1-first}','answer']
            spent=0
            assert s['trace'][0]['signature'] in plans
            for e in s['trace']:
                sig=e['signature']
                if sig is None:
                    assert e['required']>=min(WINDOW,TOTAL-spent)
                    stats['skipped '+e['stage']]+=1
                    continue
                used.add(sig)
                call=r['calls'][sig]
                it,ot=call['input_tokens'],call['output_tokens']
                cap=s['limit'] if e['stage'].startswith('reader_') else 128
                assert it==call['local_input_tokens'] and 0 <= ot <= call['max_tokens']==min(cap,WINDOW-it,TOTAL-spent-it)
                assert call['total_tokens']==it+ot<=WINDOW and call['provider']=='DeepInfra' and call['model']==r['model']
                assert not call['reasoning_tokens']
                spent+=it+ot
                if call['stop_reason']!='stop':
                    stats['truncated '+('final' if e['stage']=='answer' else 'intermediate')]+=1
                if e['stage']==f'reader_{first}':
                    full,match=quote_check(call['final_text'],case,controls[first])
                    stats['fields']+=full
                    stats['quote match']+=match
            assert spent==s['tokens']<=TOTAL
        assert used==set(r['calls'])
        for sig in used-plans:
            call=r['calls'][sig]
            assert call['generation_id'] not in generation_ids
            generation_ids.add(call['generation_id'])
            cost+=call['cost_usd']
    return len(generation_ids),cost,stats


def render(rows, cases, meta):
    def key(r):return r['id'],r['model'],r['limit'],r['seed'],r['method']
    lookup={key(r):r for r in rows}
    assert len(lookup)==len(rows)==2160
    grids={}
    tests={}
    for m in MODELS:
        for cap in LIMITS_TO_TEST:
            for ref in BASE_METHODS:
                grid=[[int(lookup[q,m,cap,z,'quoted']['equivalent'])-int(lookup[q,m,cap,z,ref]['equivalent'])
                       for z in SEEDS] for q in cases]
                k=m,cap,ref
                diffs=list(map(sum,grid))
                grids[k]=(grid,diffs,interval(diffs))
                tests[k]=cluster_test(diffs)
    adj=holm(tests)
    name={MODELS[0]:'Gemma 3 12B',MODELS[1]:'Qwen3-14B'}
    label={'split':'Old split','sequential':'Single with notes','quoted':'New handoff'}
    methods=['quoted',*BASE_METHODS]
    lines=['# Does the new handoff beat either baseline?', '',
           'Correct answers use the original reference-equivalence rubric. All three policies faced the same question, model, seed, and token caps in each comparison. [Design and reproduction](README.md) · [New answer grades](answer_review.jsonl)', '',
           '| Model | Reader limit | New / 180 | Old split / 180 | Single / 180 |','|---|---:|---:|---:|---:|']
    def total(m,cap,method,seeds):
        return sum(lookup[q,m,cap,z,method]['equivalent'] for q in cases for z in seeds)
    for m in MODELS:
        for cap in LIMITS_TO_TEST:
            nums=[total(m,cap,method,SEEDS) for method in methods]
            lines.append(f"| {name[m]} | {cap} | "+' | '.join(map(str,nums))+' |')
    lines+=['','## Paired differences across seeds','',
            'Accuracy differences and 95% bootstrap intervals are in percentage points. Questions are resampled with their three seeds together. Paired wins and losses count settings in which only one policy was correct. The Holm adjustment covers all eight contrasts.', '',
            '| Model | Limit | Comparator | New minus comparator (95% interval) | Paired wins / losses | Seeds led / tied / lost | Raw p | Holm p | Consistent lead |',
            '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for k,(grid,diffs,(lo,hi)) in grids.items():
        m,cap,method=k
        seeds=[sum(g[i] for g in grid) for i in range(len(SEEDS))]
        wins=sum(g.count(1) for g in grid)
        losses=sum(g.count(-1) for g in grid)
        wl=[sum(x>0 for x in seeds),seeds.count(0),sum(x<0 for x in seeds)]
        consistent=wl[0]==3 and adj[k]<.05
        def fmt(p):return f'{p:.4f}' if p>=.0001 else '<0.0001'
        lines.append(f"| {name[m]} | {cap} | {label[method]} | {100*sum(diffs)/180:+.1f} ({lo:+.1f}, {hi:+.1f}) | {wins} / {losses} | {' / '.join(map(str,wl))} | {fmt(tests[k])} | {fmt(adj[k])} | {'yes' if consistent else 'no'} |")
    lines+=['','## Per-seed results','', 'Each cell gives the number correct on the same 60 questions.', '',
            '| Model | Limit | Seed | New handoff | Old split | Single with notes |','|---|---:|---:|---:|---:|---:|']
    for m in MODELS:
        for cap in LIMITS_TO_TEST:
            for z in SEEDS:
                lines.append(f'| {name[m]} | {cap} | {z} | '+' | '.join(str(total(m,cap,method,[z])) for method in methods)+' |')
    outcomes=Counter((lookup[q,m,cap,z,'sequential']['equivalent'],lookup[q,m,cap,z,'split']['equivalent'],
                      lookup[q,m,cap,z,'quoted']['equivalent'])
                     for q in cases for m in MODELS for cap in LIMITS_TO_TEST for z in SEEDS)
    lines+=['','## Previously audited losses','',
            '| Single-agent outcome | Old team outcome | New team correct | New team wrong |',
            '|---|---|---:|---:|']
    for single,old in [(True,False),(False,True),(True,True),(False,False)]:
        lines.append(f"| {'Correct' if single else 'Wrong'} | {'Correct' if old else 'Wrong'} | "
                     f"{outcomes[single,old,True]} | {outcomes[single,old,False]} |")
    lead=sum(all(sum(g[i] for g in grid)>0 for i in range(len(SEEDS))) and adj[k]<.05
             for k,(grid,_,_) in grids.items() if k[2]=='sequential')
    old_led=sum(sum(g[i] for g in grid)>0 for k,(grid,_,_) in grids.items() if k[2]=='split' for i in range(len(SEEDS)))
    counts={method:sum(r['equivalent'] for r in rows if r['method']==method) for method in methods}
    lines[2:2]=[f"The new team scored **{counts['quoted']}/720** on reference-equivalent answers. The old team scored **{counts['split']}/720** and the single agent with notes scored **{counts['sequential']}/720**. The new team led the old team in **{old_led}/12** seed comparisons. It met the consistency criterion against the single agent in **{lead}/4** model–allowance settings.",'']
    count,cost,stats=meta
    lines+=['','## Budget and format checks','',
            f"All 720 new evaluations used the original 7,168-token window and 14,000-token total cap. The provider returned {count:,} fresh generations at a recorded cost of ${cost:.4f}. The 360 original plans counted toward the token budget each time they were reused. The new team skipped the final call for budget reasons in {stats['skipped answer']} of 720 evaluations. There were {stats['truncated final']} truncated final responses and {stats['truncated intermediate']} truncated intermediate responses.",'',
            f"The first reader produced four nonempty labeled fields in {stats['fields']}/720 evaluations. In {stats['quote match']}/720, the entire quote field matched a contiguous span of the cited first-batch passage after normalizing whitespace and typographic quotation marks. This text check does not establish that the quote supports the claim.",'',
            '| Policy | Reference-equivalent / 720 | Strict exact / 720 | Mean tokens per evaluation |','|---|---:|---:|---:|']
    for method in methods:
        sub=[r for r in rows if r['method']==method]
        lines.append(f"| {label[method]} | {sum(r['equivalent'] for r in sub)} | {sum(r['strict_em'] for r in sub)} | {mean(r['tokens'] for r in sub):,.0f} |")
    lines+=['','The same 60 questions recur across settings. The handoff was designed after inspecting earlier errors on this cohort. A fresh cohort would be needed to estimate how well this change generalizes.', '']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=DEST)
    p.add_argument('--baseline',type=Path,default=BASELINE)
    p.add_argument('--out',type=Path)
    p.add_argument('--pending',action='store_true')
    a=p.parse_args()
    cases={c['id']:c for c in map(json.loads,gzip.open(a.baseline/'cases.jsonl.gz','rt'))}
    records=[json.loads(f.read_text()) for f in sorted((a.dir/'runs').glob('*.json'))]
    decisions=json.loads((a.baseline/'review_decisions.json').read_text())
    local=a.dir/'review_decisions.json'
    if local.exists():
        new=json.loads(local.read_text())
        assert not (set(new)&set(decisions)) and all(v in (0,1) for v in new.values())
        decisions.update(new)
    fresh,pending=observations(records,cases,decisions)
    if a.pending:
        for r in pending:
            c=cases[r['id']]
            print(json.dumps(dict(**r,question=c['question'],gold=c['answers']),ensure_ascii=False))
        return
    if pending:
        raise ValueError(f'{len(pending)} unique predictions require review')
    meta=audit(records,cases,a.baseline)
    old=list(map(json.loads,(a.baseline/'answer_review.jsonl').open()))
    assert len(fresh)==720 and len(old)==1440
    report=render(fresh+old,cases,meta)
    out=a.out or a.dir
    out.mkdir(exist_ok=True,parents=True)
    (out/'RESULTS.md').write_text(report)
    (out/'answer_review.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in fresh))
    print(report)


if __name__=='__main__':
    main()
