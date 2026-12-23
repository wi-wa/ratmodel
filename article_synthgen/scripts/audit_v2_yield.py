"""Read-only analysis of completed V2 continuation shards and the frozen input queue.

Run with the generation venv and --shards 17 to reproduce the initial diagnosis.
Output contains aggregate counts, never prompts, article text or personal identifiers.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import os
import re
import sqlite3

import orjson as j

from v2_queue import OUT, PILOT
from v2_pilot import CHECKS, TARGET, norm
from v2_inputs import digest
from v2_continue import PROMPTS, VERSION

FLAG = re.compile(r"\b(fidelity|relevance|novelty|privacy)[\s*.():–—-]+(pass|fail)\b",re.I)
EARLIER = re.compile(r'\b(?:earlier|extracts?|previous|prior (?:article|draft))\b', re.I)
BRIEF = re.compile(r'\beditorial (?:assignment|brief)\b',re.I)


def read(path):
    return j.loads(path.read_bytes())


def length(n):
    return '<1500' if n<1500 else '1500-3999' if n<4000 else '4000-11999' if n<12000 else '12000+'


def group(x):
    m=x['parts'][0]['meta']
    return (x['kind'],length(m['fresh_chars']),int(bool(m['prior'])))


def cap(x):
    return 1 if x['kind']=='synthesis' or x['parts'][0]['meta']['fresh_chars']<1500 else 3


def branch_group(x):
    p=x['parts'][0]
    m=p['meta']
    ratio=len(p['evidence']['body'])/max(1,m['fresh_chars'])
    name='under1' if ratio<1 else '1to4' if ratio<4 else '4to10' if ratio<10 else '10plus'
    return ['branch/prior/'+str(int(bool(m['prior']))),'branch/ratio/'+name]


def qfile(i):
    return OUT/'queue'/f'{i:04}.jsonl'


def records(path):
    with path.open('rb') as f:
        yield from map(j.loads,f)


def capacity(i):
    path=qfile(i)
    assert digest(path)==read(path.with_suffix('.json'))['sha256']
    result=defaultdict(Counter)
    for x in records(path):
        k=x['kind']
        c=cap(x)
        groups=['total',k,'/'.join(map(str,group(x)))]
        if k=='branch':groups.extend(branch_group(x))
        for idx in groups:
            result[idx].update(inputs=1,cap=c,second=int(bool(x.get('second'))),
                               thin=int(c==1 and k!='synthesis'))
    return result


def ledger(path):
    return sqlite3.connect(f'file:{path}?mode=ro&immutable=1',uri=True)


def texts(p):
    e=p['evidence']
    if e['comments']:
        return [norm(c['body']) for c in e['comments'] if c['fresh']]
    return [norm(e['body'])]


def decision(x,b,seen,fresh):
    # First reason a non-skip brief doesn't get sent, before the per-input cap.
    pair=len(fresh)==2
    if norm(b['evidence']) in seen:return 'repeated_evidence'
    if (b['kind']=='synthesis')!=pair:return 'wrong_kind'
    if len(b['brief'])<30:return 'short_brief'
    for t,key in zip(fresh,['evidence','second']):
        s=norm(b[key])
        if len(s.split())<4:return 'short_quote'
        if not any(s in body for body in t):
            e=x['parts'][0]['evidence']
            if not pair and e['comments']:
                if s in norm(e['body']):return 'quote_in_post'
                if any(s in norm(c['body']) for c in e['comments'] if not c['fresh']):
                    return 'quote_in_parent'
            return 'unmatched_quote'
    return 'ok'


def analyze(i):
    folder=OUT/'shards'/f'{i:04}'
    meta=read(folder/'complete.json')
    assert meta['prompt_hash']==VERSION
    assert digest(folder/'provisional.jsonl')==meta['sha256']
    assert not (folder/'ledger.sqlite-wal').exists()
    xs={x['id']:x for x in records(qfile(i))}
    exports={x['uid']:x['tokens'] for x in records(folder/'provisional.jsonl')}
    copies=read(folder/'copy_rejections.json')
    totals=defaultdict(Counter)
    by_input=defaultdict(Counter)
    plans={}; writers={}; reviews={}; starts=defaultdict(list); finishes=defaultdict(list)
    with closing(ledger(folder/'ledger.sqlite')) as c:
        for key,sid,stage,started,finished,request,response,result,error in c.execute(
                'SELECT id,sample,stage,started,finished,request,response,result,error FROM attempts ORDER BY rowid'):
            assert finished
            starts[stage].append(started); finishes[stage].append(finished)
            res=j.loads(result) if result else None
            messages=j.loads(request)['messages']
            assert messages[0]['content']==PROMPTS[stage]
            req=messages[1]['content']
            usage=j.loads(response).get('usage',{})
            totals['work/'+stage].update(jobs=1,prompt=usage.get('prompt_tokens',0),
                                         decode=usage.get('completion_tokens',0))
            if error:totals['errors/'+stage][error[:90]]+=1
            if stage=='plan':
                assert key==sid+'/plan' and sid not in plans
                assert j.loads(req)==[p['evidence'] for p in xs[sid]['parts']]
                plans[sid]=res
            elif stage=='write':
                s,_,letter=key.split('/')
                assert s==sid
                source,instruction=req.split('\nEditorial assignment: ',1)
                assert j.loads(source)==[p['evidence'] for p in xs[sid]['parts']]
                assert instruction.endswith(j.dumps(plans[sid][letter]).decode())
                writers[key]=res
            else:
                assert stage=='review'
                wk=key.removesuffix('/review')
                src,extra=req.split('\n',1)
                details=j.loads(extra)
                assert j.loads(src)==[p['evidence'] for p in xs[sid]['parts']]
                assert details['draft']==writers[wk]['text']
                reviews[wk]=(res,details['earlier_extracts'])
    assert len(plans)==len(xs)
    dispatched=set()
    for sid,x in xs.items():
        b=by_input[sid]; m=x['parts'][0]['meta']; b.update(inputs=1,cap=cap(x))
        plan=plans[sid]
        admitted=0
        if plan is None:b['plan_error']+=1
        else:
            fresh=list(map(texts,x['parts']))
            seen=set()
            for l,v in plan.items():
                if v['kind']=='skip':
                    b['skip']+=1
                    continue
                b['offered']+=1
                reason=decision(x,v,seen,fresh)
                if reason!='ok':
                    b[reason]+=1
                    continue
                if admitted==cap(x):
                    b['cap_blocked']+=1
                    continue
                seen.add(norm(v['evidence']))
                admitted+=1
                key=sid+'/plan/'+l
                dispatched.add(key)
                b['dispatched']+=1
                if writers[key] is None:b['write_error']+=1
            if not b['offered']:b['skip_all']+=1
            elif not admitted:
                b['no_valid_brief']+=1
                if b['quote_in_post']==b['offered']:b['all_quotes_in_post']+=1
                if b['wrong_kind']==b['offered']:b['all_wrong_kind']+=1
        b['dispatch_'+str(admitted)]+=1
        b['second']+=int(bool(x.get('second')))
    assert dispatched==set(writers)
    assert set(reviews).isdisjoint(copies)
    assert set(reviews)|set(copies)=={k for k,v in writers.items() if v is not None}
    # Match the actual 860-character comparisons in each recorded review to their
    # eventual outcomes. Older shards index only provisional passes.
    good={v['text'][:860] for k,v in writers.items() if k in exports}
    bad={v['text'][:860] for k,v in writers.items() if v and k not in exports} - good
    for key,value in writers.items():
        if not value:continue
        sid,_,letter=key.split('/')
        x=xs[sid]; kind=x['kind']; b=by_input[sid]; t=value['tokens']
        r,extracts=reviews.get(key,(None,[]))
        d=Counter(valid=1,raw_tokens=t)
        if BRIEF.search(value['text']):d['draft_mentions_brief']+=1
        if r:
            assert all(type(r[k]) is bool for k in CHECKS)
            flags=[k for k in CHECKS if not r[k]]
            code='+'.join(flags) or 'pass'
            for k in flags:d['fail_'+k]+=1
            if 'fidelity' in flags and BRIEF.search(r['reason']):d['fidelity_mentions_brief']+=1
            # Only directly stated single verdicts, no guesses from the absence of keywords.
            explicit=defaultdict(set)
            for k,v in FLAG.findall(r['reason'].lower()):explicit[k].add(v=='pass')
            conflict=False
            for k,vs in explicit.items():
                if len(vs)==1:
                    totals['verdicts/'+k][str(next(iter(vs)))+' stated, '+str(r[k])+' stored']+=1
                    if r[k] not in vs:
                        conflict=True
                        d['conflict_'+k]+=1
            if conflict:d['any_conflict']+=1
            if len(flags)==1 and explicit[flags[0]]=={True}:d['sole_veto_explicit_pass']+=1
            if 'novelty' in flags and not extracts:d['novelty_no_extracts']+=1
            if 'novelty' in flags and EARLIER.search(r['reason']):d['novelty_mentions_comparison']+=1
            if any(s in bad for s in extracts):
                d['saw_later_rejection']+=1
                if code=='novelty':
                    d['novelty_only_with_rejection']+=1
                    d['novelty_only_with_rejection_tokens']+=t
                    if all(s in bad for s in extracts):
                        d['only_rejected_references']+=1
                        d['only_rejected_references_tokens']+=t
                        if EARLIER.search(r['reason']):d['only_rejected_mentions_comparison']+=1
            sibling=[s for s in 'ABC' if s<letter and writers.get(sid+'/plan/'+s)]
            if sibling:
                d['has_sibling']+=1
                if all(sid+'/plan/'+s not in exports for s in sibling):
                    d['older_siblings_all_rejected']+=1
                    if code=='novelty':d['only_novelty_older_rejected']+=1
        else:code='copy' if key in copies else 'review_error'
        d['reason_'+code]+=1
        if code=='pass':
            d.update(kept=1,tokens=t)
            assert exports[key]==t
        else:assert key not in exports
        b.update(d)
        for g in ('reason/'+code,'form/'+plans[sid][letter]['kind'],'slot/'+letter,
                  'length/'+str(min(4,t//1000)), 'extracts/'+str(min(4,len(extracts))),
                  'kind_slot/'+kind+'/'+letter):
            totals[g].update(d)
    for sid,x in xs.items():
        b=by_input[sid]
        b['yield_'+str(b['kept'])]+=1
        kind,n,prior=group(x)
        groups=['total','kind/'+kind, 'stratum/'+kind+'/'+n+'/'+str(prior),
                'size/'+n,'prior/'+str(prior),'source/'+x['parts'][0]['meta']['source']]
        if kind=='branch':groups.extend(branch_group(x))
        for g in groups:
            totals[g].update(b)
    for k,v in [('inputs','inputs'),('valid','valid_drafts'),('kept','provisional'),('tokens','provisional_tokens')]:
        assert totals['total'][k]==meta['counts'][v]
    times=totals['time']
    first=min(starts['write']+starts['plan'])
    last=max(finishes['write']+finishes['plan'])
    times.update(total=meta['time']-first,writing=last-first,
                 retrieval=min(starts['review'])-last,
                 review=max(finishes['review'])-min(starts['review']),
                 finalization=meta['time']-max(finishes['review']))
    for label,start,end in [('draft',first,finishes['write']+finishes['plan']),
                            ('review',min(starts['review']),finishes['review'])]:
        times[label+'_tail_1pct']=max(end)-sorted(end)[int(len(end)*.99)]
    return totals


def combine(results):
    result=defaultdict(Counter)
    for r in results:
        for k,v in r.items():result[k].update(v)
    return result


def pilot_repeats():
    # Separate experiment with earlier prompts, never pooled with continuation results.
    second={x['id'] for x in records(PILOT/'inputs.jsonl') if x.get('second')}
    copies=read(PILOT/'copy_rejections.json')
    with closing(ledger(PILOT/'pilot.sqlite')) as c:
        ok={key:j.loads(r) for key,sid,r in c.execute(
            'SELECT id,sample,result FROM attempts WHERE result IS NOT NULL') if sid in second}
    result=defaultdict(Counter)
    for sid in second:
        for step in ('plan','again'):
            count=result[step]
            count.update(inputs=1,planned=int(sid+'/'+step in ok))
            for slot in 'ABC':
                k='/'.join((sid,step,slot))
                if k not in ok:continue
                count.update(valid=1,raw_tokens=ok[k]['tokens'])
                r=ok.get(k+'/review')
                if k not in copies and r and all(r.get(check) is True for check in CHECKS):
                    count.update(kept=1,tokens=ok[k]['tokens'])
    return result


def telemetry(shards):
    end=read(OUT/f'shards/{shards-1:04}/complete.json')['time']
    first=None
    peak=0
    with (OUT/'client.log').open('rb') as f:
        for line in f:
            if not line.startswith(b'{"time"'):continue
            point=j.loads(line)
            if point['time']>end:break
            if first is None:first=point['time']
            last=point['replicas'].values()
            peak=max(peak,sum(g['num_preemptions_total'] for g in last))
    return dict(seconds=end-first,peak_preemptions=peak,
                cache_hits=sum(g['prefix_cache_hits_total'] for g in last),
                cache_queries=sum(g['prefix_cache_queries_total'] for g in last))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shards',type=int,default=17)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    out=OUT.parent/'yield-audit-20261219'
    out.mkdir(mode=0o700,exist_ok=True)
    os.umask(0o077)
    q=read(OUT/'queue/complete.json')
    if not 1 <= args.shards <= q['shards'] or not (OUT/f'shards/{args.shards-1:04}/complete.json').is_file():
        p.error('Select a prefix of completed shards')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        caps=combine(pool.map(capacity,range(q['shards'])))
        assert {k:caps[k]['inputs'] for k in q['counts']}==q['counts']
        print('Capacity',caps['total'],flush=True)
        (out/'capacity.json').write_bytes(j.dumps(caps,option=j.OPT_INDENT_2))
        stats=combine(pool.map(analyze,range(args.shards)))
    estimate={}
    for key in ('tokens','raw_tokens','kept','valid'):
        estimate[key]=sum(stats['kind/'+k][key]*n/stats['kind/'+k]['inputs'] for k,n in q['counts'].items())
    weighted=Counter()
    for key,v in caps.items():
        if key.count('/')!=2 or key.startswith(('branch/prior/','branch/ratio/')):continue
        group_stats=stats['stratum/'+key] or stats['kind/'+key.split('/')[0]]
        for metric in estimate:
            weighted[metric]+=group_stats[metric]*v['inputs']/group_stats['inputs']
    result=dict(shards=args.shards,target=TARGET,estimate=estimate,weighted=weighted,
                pilot_repeats=pilot_repeats(),telemetry=telemetry(args.shards),stats=stats)
    (out/f'yield-{args.shards}.json').write_bytes(j.dumps(result,option=j.OPT_INDENT_2))
    print(stats['total'],estimate)


if __name__=='__main__':
    main()
