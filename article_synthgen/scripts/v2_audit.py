"""Blind model review and sampling for independent review. Never promote pilot rows to training."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import math
import random
import re
import sqlite3
import threading
import time

import orjson

from v2_inputs import RUN, ROOT, TARGET, encoder, overlaps

LOCAL = threading.local()
STOP = set('would their about there which should other could because every where still after these those another first before things between better something really people thing through different under while being might world model using example'.split())


def terms(text):
    return set(re.findall('[a-z]{5,}',text.lower()))-STOP


def sim(a,b):
    return len(a&b)/math.sqrt(max(1,len(a)*len(b)))


def shingles(text):
    words=re.findall(r'\w+',text.lower())
    return set(zip(words,words[1:],words[2:],words[3:],words[4:]))


def prior_candidates(parents,text):
    if not hasattr(LOCAL,'db'):
        LOCAL.db=sqlite3.connect(f'file:{RUN}/prior.sqlite?mode=ro&immutable=1',uri=True)
        LOCAL.export=(ROOT/'outputs/corpus/pretrain.jsonl').open('rb')
    conn=LOCAL.db
    if conn.execute('select 1 from old where digest=?',(hashlib.sha256(text.encode()).digest(),)).fetchone():
        return None
    leads={}
    for parent in parents:
        leads.update(conn.execute('SELECT old.id,leads.lead FROM old JOIN leads ON old.id=leads.rowid WHERE old.parent=?',(parent,)))
    query=terms(text[:650])
    words=sorted(query,key=lambda w:(w not in terms(text[:120]),-len(w),w))[:6]
    for keys in (words[:3],words[3:]):
        if len(keys)>=2:
            leads.update(conn.execute('SELECT rowid,lead FROM leads WHERE leads MATCH ? LIMIT 80',
                                      (' '.join('"'+w+'"' for w in keys),)))
    top=sorted(leads,key=lambda i:(-sim(query,terms(leads[i])),i))[:3]
    result=[]
    for i in top:
        off,size=conn.execute('SELECT offset,size FROM old WHERE id=?',(i,)).fetchone()
        LOCAL.export.seek(off)
        result.append(orjson.loads(LOCAL.export.read(size))['text'])
    return result


def review_input(item):
    x,key,text,other=item
    prior=prior_candidates([p['meta']['canonical_id'] for p in x['parts']],text)
    if prior is None:return key,None,'exact match to V1'
    sources=[orjson.dumps(p['evidence']).decode() for p in x['parts']]
    grams=shingles(text)
    for ref in sources+prior+other:
        if len(grams & shingles(ref))>.55*len(grams):
            return key,None,'near copy'
    return key,dict(draft=text,earlier_extracts=[r[:860] for r in prior+other]),None


def save(name,x):
    path=RUN/name
    tmp=path.with_suffix('.part')
    tmp.write_bytes(orjson.dumps(x,option=orjson.OPT_INDENT_2))
    tmp.replace(path)


def prepare(xs,db):
    if not (RUN/'prior.sqlite').exists():
        raise RuntimeError('Prior index incomplete')
    # Rank earlier pilot leads by shared terms. Include siblings even if phrased differently.
    postings=defaultdict(list)
    by_parent=defaultdict(list)
    leads={}
    docs={}
    work=[]
    exclude={}
    for key,r in sorted(db.done.items()):
        if not r or 'text' not in r:continue
        x=xs[key.split('/')[0]]
        text=r['text']
        words=terms(text[:650])
        score=Counter(j for w in sorted(words) for j in postings[w])
        parents=[p['meta']['canonical_id'] for p in x['parts']]
        neighbors={j for parent in parents for j in by_parent[parent]}
        neighbors.update(j for j,n in score.most_common(10) if n>=4)
        best=sorted(neighbors,key=lambda j:(-sim(words,leads[j]),j))[:3]
        work.append((x,key,text,[docs[j] for j in best]))
        if key.endswith('/baseline'):continue
        for w in words:postings[w].append(key)
        for parent in parents:by_parent[parent].append(key)
        leads[key]=words
        docs[key]=text
    jobs=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key,data,error in pool.map(review_input,work):
            if error:exclude[key]=error
            else:jobs.append((key.split('/')[0],key+'/review',data))
    save('copy_rejections.json',exclude)
    print('review queue',len(jobs),'copy exclusions',len(exclude),flush=True)
    return jobs


def finish(xs,db):
    checks=['fidelity','relevance','novelty','privacy']
    passed,failed=[],[]
    totals=Counter()
    per_kind=defaultdict(Counter)
    excluded=orjson.loads((RUN/'copy_rejections.json').read_bytes())
    for key,r in sorted(db.done.items()):
        if not r or 'text' not in r:continue
        assert r['tokens']==len(encoder().encode_ordinary(r['text'])) and not overlaps(r['text'])
        review=db.done.get(key+'/review')
        good=review and all(review[k] is True for k in checks) and key not in excluded
        sid=key.split('/')[0]
        kind=xs[sid]['kind']
        if key.endswith('/baseline'):
            totals['baseline_valid']+=1
            totals['baseline_pass']+=int(bool(good))
            continue
        family=db.done[key.rsplit('/',1)[0]][key[-1]]['kind']
        per_kind[kind]['valid']+=1
        if good:
            passed.append(key)
            totals['provisional_tokens']+=r['tokens']
            per_kind[kind]['pass']+=1
            per_kind[kind]['tokens']+=r['tokens']
            totals[family+'_tokens']+=r['tokens']
        else:failed.append(key)
    rng=random.Random(219)
    sample=rng.sample(passed,min(400,len(passed)))+rng.sample(failed,min(100,len(failed)))
    rng.shuffle(sample)
    chosen=set(passed)
    with (RUN/'blind.jsonl').open('wb') as f:
        for i,key in enumerate(sample):
            x=xs[key.split('/')[0]]
            f.write(orjson.dumps(dict(id=i,evidence=[p['evidence'] for p in x['parts']],
                                      text=db.done[key]['text']))+b'\n')
    save('blind_key.json',[dict(key=k,passed=k in chosen) for k in sample])
    result=dict(time=time.time(),phase='independent review pending',target=TARGET,training_tokens=0,
                provisional=len(passed),rejected=len(failed),totals=totals,per_kind=per_kind,
                blind_sample=len(sample),completed=db.counts)
    save('pilot_summary.json',result)
    save('status.json',result)
