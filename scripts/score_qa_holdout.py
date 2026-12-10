"""Score the independent MuSiQue handoff comparison with question-clustered uncertainty."""
import argparse
import gzip
import json
from pathlib import Path

from prepare_qa import words
from run_qa_handoff import ROOT, digest
from run_qa_replication import MODELS, SEEDS, LIMITS_TO_TEST
from score_qa_length import holm
from score_qa_quoted_handoff import audit
from score_qa_replication import observations, validate, interval, cluster_test

DEST = ROOT / 'results' / 'qa_handoff_holdout'
METHODS = ('quoted', 'split', 'sequential')
NAMES = {'quoted': 'New handoff', 'split': 'Old split team', 'sequential': 'Single with notes'}
MARGIN = 5


def verify_sample(cases):
    prior = list(map(json.loads, gzip.open(ROOT/'results/qa_replication/cases.jsonl.gz', 'rt')))
    prior += [c for c in map(json.loads, (ROOT/'results/qa_pilot/cases.jsonl').open()) if c['dataset']=='musique']
    seen_text = {words(c['question']) for c in prior}
    seen_hops = {h for c in prior for h in c['id'].split('__')[1].split('_')}
    assert len(cases)==60
    for c in cases.values():
        hops = set(c['id'].split('__')[1].split('_'))
        text = words(c['question'])
        assert text not in seen_text and not (hops & seen_hops)
        seen_text.add(text)
        seen_hops.update(hops)


def paired(rows, cases, settings, comparator):
    differences = []
    wins = losses = 0
    for q in cases:
        values = []
        for m, cap, seed in settings:
            a = rows[q,m,cap,seed,'quoted']['equivalent']
            b = rows[q,m,cap,seed,comparator]['equivalent']
            values.append(int(a)-int(b))
        differences.append(sum(values))
        wins += values.count(1)
        losses += values.count(-1)
    # The original interval helper scales by three decoding seeds per question.
    # Rescale question totals to that convention when pooling more settings.
    lo,hi = interval([d*len(SEEDS)/len(settings) for d in differences])
    diff = 100*sum(differences)/(len(differences)*len(settings))
    return diff, lo, hi, wins, losses, differences


def render(cases, scored, old_meta, new_meta):
    rows = {(r['id'],r['model'],r['limit'],r['seed'],r['method']):r for r in scored}
    assert len(rows)==len(scored)==2160
    settings = [(m,cap,seed) for m in MODELS for cap in LIMITS_TO_TEST for seed in SEEDS]
    def total(method,group,field='equivalent'):
        return sum(rows[q,m,cap,z,method][field] for q in cases for m,cap,z in group)
    def counts(group):
        return ' | '.join(str(total(method,group)) for method in METHODS)
    def model_name(m):
        return 'Gemma 3 12B' if m==MODELS[0] else 'Qwen3-14B'
    def pformat(p):
        return f'{p:.4f}' if p >= 0.0001 else '<0.0001'
    lines=['# Fresh 60-question handoff replication','',
           'Primary scores count answers equivalent to the supplied reference. Each policy had 720 evaluations on 60 held-out MuSiQue questions. Pooled intervals resample whole questions with all twelve settings kept together. [Design and reproduction](README.md) · [Reviewed answers](answer_review.jsonl)','',
           '| Policy | Reference-equivalent | Accuracy | Strict exact | Mean tokens used |',
           '|---|---:|---:|---:|---:|']
    for method in METHODS:
        ok=total(method,settings)
        lines.append(f"| {NAMES[method]} | {ok}/720 | {100*ok/720:.1f}% | {total(method,settings,'strict_em')}/720 | {total(method,settings,'tokens')/720:,.0f} |")
    lines+=['','## Overall paired comparisons','',
            '| Comparator | New minus comparator, percentage points (95% interval) | New only correct | Comparator only correct | Prespecified criterion |',
            '|---|---:|---:|---:|---|']
    for base in METHODS[1:]:
        d,lo,hi,w,l,_=paired(rows,cases,settings,base)
        margin=0 if base=='split' else -MARGIN
        criterion='superiority' if base=='split' else 'within 5 points'
        result='met' if lo>margin else 'not established'
        lines.append(f'| {NAMES[base]} | {d:+.1f} ({lo:+.1f}, {hi:+.1f}) | {w} | {l} | {criterion}, {result} |')
    old_delta=(total('quoted',settings)-total('split',settings))/len(settings)/len(cases)*100
    single_delta=(total('quoted',settings)-total('sequential',settings))/len(settings)/len(cases)*100
    lines[2:2]=[f"On the fresh cohort the new handoff's accuracy difference was **{old_delta:+.1f} percentage points against the old team** and **{single_delta:+.1f} points against the single agent taking notes**. The overall comparison below tests the preselected five-point margin for keeping up with the single agent.",'']
    lines+=['','## Per-model comparisons','',
            'Each condition has 180 evaluations. Intervals retain the three seeds for each question. The adjusted p-values use two-sided question-level sign flips with Holm correction over eight contrasts. A consistent lead requires an adjusted p-value below 0.05 and a lead on every seed.','',
            '| Model | Ceiling | New | Old | Single |','|---|---:|---:|---:|---:|']
    per={};ps={};led={}
    for m in MODELS:
        for cap in LIMITS_TO_TEST:
            group=[(m,cap,z) for z in SEEDS]
            lines.append(f'| {model_name(m)} | {cap} | {counts(group)} |')
            for base in METHODS[1:]:
                key=m,cap,base
                per[key]=paired(rows,cases,group,base)
                ps[key]=cluster_test(per[key][-1])
                net=[total('quoted',[s])-total(base,[s]) for s in group]
                led[key]=(sum(v>0 for v in net),net.count(0),sum(v<0 for v in net))
    adjusted=holm(ps)
    lines+=['','| Model | Ceiling | Comparator | Difference, pp (95% interval) | Wins / losses | Seeds led / tied / lost | Raw p | Holm p | Consistent lead |',
            '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for k,(d,lo,hi,w,l,_) in per.items():
        m,cap,base=k
        yes=led[k][0]==len(SEEDS) and adjusted[k]<.05
        lines.append(f"| {model_name(m)} | {cap} | {NAMES[base]} | {d:+.1f} ({lo:+.1f}, {hi:+.1f}) | {w} / {l} | {' / '.join(map(str,led[k]))} | {pformat(ps[k])} | {pformat(adjusted[k])} | {'yes' if yes else 'no'} |")
    lines+=['','## By decoding seed','','Counts are correct out of 60.','',
            '| Model | Ceiling | Seed | New | Old | Single |','|---|---:|---:|---:|---:|---:|']
    for m,cap,z in settings:
        lines.append(f'| {model_name(m)} | {cap} | {z} | {counts([(m,cap,z)])} |')
    count,_,cost,_,old_cut=old_meta
    new_count,new_cost,new_cut=new_meta
    lines+=['','## Run audit','',
            f'The two baseline policies used {count:,} distinct provider generations. The new handoff used {new_count:,} additional generations, reusing the paired original plans and charging their tokens to its own budget. Total recorded cost was ${cost+new_cost:.4f}. Every policy evaluation was checked against its 7,168-token per-call window and 14,000-token total cap.','',
            '| Policy | Unaffordable final calls | Truncated final answers |',
            '|---|---:|---:|']
    for method in METHODS:
        if method=='quoted':
            skip,cut=new_cut['skipped answer'],new_cut['truncated final']
        else:
            skip=sum(old_cut[m,cap,method,'skipped_answer'] for m in MODELS for cap in LIMITS_TO_TEST)
            cut=sum(old_cut[m,cap,method,'final'] for m in MODELS for cap in LIMITS_TO_TEST)
        lines.append(f'| {NAMES[method]} | {skip} | {cut} |')
    lines+=['',f"The requested four nonempty fields were detected in {new_cut['fields']}/720 handoffs. In {new_cut['quote match']}/720, the full quote field matched a contiguous span of the cited first-batch text under the previous whitespace and quotation-mark normalization.",'']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=DEST)
    p.add_argument('--out',type=Path)
    p.add_argument('--pending',action='store_true')
    a=p.parse_args()
    corpus=a.dir/'baseline/cases.jsonl.gz'
    cases={r['id']:r for r in map(json.loads,gzip.open(corpus,'rt'))}
    verify_sample(cases)
    old,quoted=([json.loads(f.read_text()) for f in sorted((a.dir/d/'runs').glob('*.json'))] for d in ('baseline','handoff'))
    decisions_path=a.dir/'review_decisions.json'
    decisions=json.loads(decisions_path.read_text()) if decisions_path.exists() else {}
    assert all(v in (0,1) for v in decisions.values())
    rows,pending=observations(old+quoted,cases,decisions)
    if a.pending:
        for r in pending:
            c=cases[r['id']]
            print(json.dumps(dict(**r,question=c['question'],gold=c['answers']),ensure_ascii=False))
        return
    if pending:raise ValueError(f'{len(pending)} answers still require review')
    meta=validate(old,cases,digest(corpus))
    new_meta=audit(quoted,cases,a.dir/'baseline')
    report=render(cases,rows,meta,new_meta)
    out=a.out or a.dir
    out.mkdir(parents=True,exist_ok=True)
    (out/'RESULTS.md').write_text(report)
    (out/'answer_review.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(report)


if __name__=='__main__':
    main()
