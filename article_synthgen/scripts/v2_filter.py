"""Retrieve possible duplicate articles and independently recount each staged shard."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import random
import sqlite3
import time

import orjson

import v2_audit as audit
from v2_inputs import V2, digest, encoder, overlaps
from v2_pilot import CHECKS, MODEL, decode, load_sample
from v2_queue import OUT, PILOT, save


def fingerprint(text):
    return hashlib.sha256(text.strip().encode()).digest()


def insert(c, key, parents, text, shard):
    v=c.execute('insert or ignore into article(uid,digest,body,shard) values(?,?,?,?)',
                (key,fingerprint(text),text,shard))
    if not v.rowcount:return False
    c.execute('insert into openings(rowid,lead) values(?,?)',(v.lastrowid,text[:650]))
    c.executemany('insert into origin(parent,article) values(?,?)',[(p,v.lastrowid) for p in parents])
    return True


def parents(x):
    return [p['meta']['canonical_id'] for p in x['parts']]


def catalog(c):
    c.executescript("""
        CREATE TABLE IF NOT EXISTS article(id INTEGER PRIMARY KEY,uid TEXT UNIQUE,digest BLOB UNIQUE,body TEXT,shard INTEGER);
        CREATE TABLE IF NOT EXISTS origin(parent TEXT,article INTEGER,PRIMARY KEY(parent,article)) WITHOUT ROWID;
        CREATE VIRTUAL TABLE IF NOT EXISTS openings USING fts5(lead,detail=none,columnsize=0);
        CREATE TABLE IF NOT EXISTS checkpoints(shard INTEGER PRIMARY KEY, sha TEXT);
    """)
    if not c.execute('select 1 from checkpoints where shard=-1').fetchone():
        xs=load_sample()
        with closing(sqlite3.connect(f'file:{PILOT}/pilot.sqlite?mode=ro&immutable=1',uri=True)) as pilot, c:
            for key,sid,data in pilot.execute("select id,sample,result from attempts where stage='write' and result is not null"):
                insert(c,'pilot/'+key,parents(xs[sid]),orjson.loads(data)['text'],-1)
            c.execute('insert into checkpoints values(-1,?)',(digest(PILOT/'inputs.jsonl'),))


def nearest(c,x,text,n):
    query=audit.terms(text[:650])
    head=audit.terms(text[:120])
    words=sorted(query,key=lambda w:(w not in head,-len(w),w))[:6]
    leads={}
    for parent in parents(x):
        leads.update(c.execute('select article.id,substr(body,1,650) from origin join article on article.id=origin.article where parent=? and shard<? order by article.id desc limit 120',(parent,n)))
    for group in [words[:3],words[3:]]:
        if len(group)<2:continue
        leads.update(c.execute('select rowid,lead from openings where openings match ? limit 50',
                              (' '.join('"'+w+'"' for w in group),)))
    best=sorted(leads,key=lambda i:(-audit.sim(query,audit.terms(leads[i])),i))[:3]
    return [v[0] for i in best for v in c.execute('select body from article where id=? and shard<?',(i,n))]


def reviews(xs,done,dest):
    n=int(dest.name)
    rejected={}
    work=[]
    by_parent=defaultdict(list)
    seen=set()
    with closing(sqlite3.connect(OUT/'index.sqlite')) as c:
        catalog(c)
        assert c.execute('select count(*) from checkpoints where shard<?',(n,)).fetchone()[0]==n+1
        for key,data in sorted(done.items()):
            if not data or 'text' not in data:continue
            x=xs[key.split('/')[0]]
            text=data['text']
            h=fingerprint(text)
            if h in seen or c.execute('select 1 from article where digest=? and shard<?',(h,n)).fetchone():
                rejected[key]='exact V2 duplicate'
                continue
            seen.add(h)
            previous=nearest(c,x,text,n)
            for p in parents(x):
                previous.extend(by_parent[p][-3:])
                by_parent[p].append(text)
            work.append((x,key,text,previous))
    jobs=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key,data,error in pool.map(audit.review_input,work):
            if error:rejected[key]=error
            else:jobs.append((key.split('/')[0],key+'/review',data))
    save(dest/'copy_rejections.json',rejected)
    print('Review jobs',len(jobs),'copy exclusions',len(rejected),flush=True)
    return jobs


def finalize(xs,db,dest,remaining,version):
    n=int(dest.name)
    excluded=orjson.loads((dest/'copy_rejections.json').read_bytes())
    tmp=dest/'provisional.tmp'
    counts=Counter(inputs=len(xs))
    kinds=defaultdict(Counter)
    passes,failures=[],[]
    results=db.done
    with tmp.open('wb') as f:
        for key,data in sorted(results.items()):
            if not data or 'text' not in data:continue
            counts['valid_drafts']+=1
            sid,plan,slot=key.split('/')
            x=xs[sid]
            brief=results[sid+'/'+plan][slot]
            stats=kinds[brief['kind']]
            stats['drafts']+=1
            review=results.get(key+'/review')
            if key in excluded or not review or not all(review.get(k) is True for k in CHECKS):
                failures.append(key)
                continue
            if counts['provisional_tokens']>=remaining:continue
            body=orjson.loads(db.db.execute('select response from attempts where id=?',(key,)).fetchone()[0])
            assert decode('write',body)==data
            doc=dict(uid=key,source=x['parts'][0]['meta']['source'],inputs=[p['meta'] for p in x['parts']],
                     release=V2.name,assignment=brief,article_type=brief['kind'],prompt_hash=version,
                     model=MODEL['model'],model_revision=MODEL['model_revision'],response_id=body['id'],
                     review=review,independent_review_pending=True,**data)
            f.write(orjson.dumps(doc)+b'\n')
            counts['provisional']+=1
            counts['provisional_tokens']+=data['tokens']
            stats['pass']+=1
            stats['tokens']+=data['tokens']
            passes.append(key)
    counts['rejected']=len(failures)
    sha=digest(tmp)
    with closing(sqlite3.connect(OUT/'index.sqlite')) as c,c:
        existing=c.execute('select sha from checkpoints where shard=?',(n,)).fetchone()
        if existing:assert existing[0]==sha
        verified=0
        with tmp.open('rb') as f:
            for d in map(orjson.loads,f):
                assert not overlaps(d['text']) and len(encoder().encode_ordinary(d['text']))==d['tokens']
                verified+=d['tokens']
                if not existing:
                    ok=insert(c,d['uid'],[p['canonical_id'] for p in d['inputs']],d['text'],n)
                    if not ok:raise RuntimeError('Unexpected duplicate during staging')
        assert verified==counts['provisional_tokens']
        if not existing:c.execute('insert into checkpoints values(?,?)',(n,sha))
    tmp.replace(dest/'provisional.jsonl')
    rng=random.Random(20261219+n)
    audit_keys=rng.sample(passes,min(len(passes),400))+rng.sample(failures,min(len(failures),100))
    rng.shuffle(audit_keys)
    with (dest/'blind.jsonl').open('wb') as f:
        for i,key in enumerate(audit_keys):
            x=xs[key.split('/')[0]]
            f.write(orjson.dumps(dict(id=i,evidence=[p['evidence'] for p in x['parts']],text=results[key]['text']))+b'\n')
    save(dest/'blind_key.json',audit_keys)
    save(dest/'complete.json',dict(time=time.time(),sha256=sha,prompt_hash=version,
        counts=counts,types=kinds,attempts=db.counts,training_tokens=0))
