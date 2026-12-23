"""Prepare immutable input shards for the four-GPU continuation, excluding pilot evidence."""
import fcntl
import hashlib
import os
import random
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache

import orjson

from v2_inputs import (V2, RUN as PILOT, TARGET, digest, neighbors, rows, overlaps,
                       EMAIL, PHONE)

OUT = PILOT.parent / 'qwen4-2x-continue'
SIZE = 4096


def held(source, record):
    h=hashlib.sha1(f'lwraw/{source}/{record}'.encode()).digest()
    return int.from_bytes(h[:4],'big')%100==0


def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_bytes(orjson.dumps(data,option=orjson.OPT_INDENT_2))
    temp.replace(path)


def prepare():
    os.umask(0o077)
    folder=OUT/'queue'
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'build.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (folder/'complete.json').exists():return
    ready=orjson.loads((V2/'READY.json').read_bytes())
    for name in ['aliases.jsonl','records.jsonl','candidates.jsonl','citations.jsonl',
                 'comment_map.jsonl','semantic_ids.json','semantic.usearch','semantic_review.jsonl','related.jsonl']:
        assert digest(V2/name)==ready['sha256'][name],name
    assert digest(PILOT/'excluded.json')=='815805a39e2d6f680dff60cef6a2f13f5a6e4647498d51dadc1f3ecd2a6fc5a8'
    assert digest(PILOT/'inputs.jsonl')==orjson.loads((PILOT/'sample.json').read_bytes())['sha256']
    done={p['meta']['candidate_id'] for x in map(orjson.loads,(PILOT/'inputs.jsonl').open('rb')) for p in x['parts']}
    banned=set(orjson.loads((PILOT/'excluded.json').read_bytes()))
    hist=sqlite3.connect(f'file:{V2.parent}/history.sqlite?mode=ro&immutable=1',uri=True)
    declined=set(hist.execute('select source,id from declined'))
    hist.close()
    aliases=defaultdict(list)
    lookup={}
    for a in rows('aliases.jsonl'):
        key=(a['source'],a['id'])
        cid=a['canonical_id']
        aliases[cid].append(key)
        lookup[key]=cid
        if key in declined or held(*key):banned.add(cid)
    edges=[(p['left'],p['right']) for p in rows('semantic_review.jsonl')]
    edges.extend((lookup[tuple(p['left'])],lookup[tuple(p['right'])]) for p in rows('related.jsonl'))
    while True:
        before=len(banned)
        for a,b in edges:
            if a in banned or b in banned:banned.update((a,b))
        if len(banned)==before:break
    rec={r['canonical_id']:r for r in rows('records.jsonl')}
    grouped=defaultdict(list)
    docs={}
    for c in rows('candidates.jsonl'):
        cid=c['canonical_id']
        if c['held_out'] or cid in banned or c['candidate_id'] in done:continue
        if rec[cid]['quality']!='candidate' or rec[cid]['excluded']:continue
        grouped[cid].append(c)
        if c['kind']=='document' and c['body_span'][0]==0 and c['body_span'][1]>=2500:docs[cid]=c
    print('eligible parents',len(grouped),'pilot exclusions',len(done),'split and other exclusions',len(banned),flush=True)
    comments=defaultdict(set)
    for a in rows('comment_map.jsonl'):
        if a['canonical_id'] in grouped:comments[a['canonical_id']].update(a['comments'].values())
    rng=random.Random(2026121904)
    # Each parent gets one turn per pass. Prefer substantial new evidence on the first turn.
    passes=defaultdict(list)
    for cid,cs in grouped.items():
        rng.shuffle(cs)
        cs.sort(key=lambda c:(c['kind'] not in ('document','tail'),-len(c['new_ids'])))
        for depth,c in enumerate(cs):passes[depth].append(c)
    for cs in passes.values():rng.shuffle(cs)
    pairs=[]
    seen=set()
    uses=Counter()
    def propose(a,b):
        if a==b or a not in docs or b not in docs or max(uses[a],uses[b])>=2:return
        if (a,b) in seen or (b,a) in seen:return
        seen.add((a,b))
        uses.update((a,b))
        pairs.append([docs[a],docs[b]])
    for link in rows('citations.jsonl'):propose(link['citing_id'],link['cited_id'])
    for a,b in neighbors():
        if rec[a]['source']!=rec[b]['source']:propose(a,b)
    rng.shuffle(pairs)
    print('possible comparisons',len(pairs),flush=True)

    @lru_cache(None)
    def source(s):
        name=f'sources/{s}.jsonl'
        assert digest(V2/name)==ready['sha256'][name]
        return (V2/name).open('rb')

    @lru_cache(64)
    def record(cid):
        r=rec[cid]; f=source(r['source'])
        f.seek(r['offset'])
        x=orjson.loads(f.read(r['bytes']))
        assert x['id']==cid and cid not in banned and not x['metadata']['held_out']
        return x,{z['id']:z['body'] for z in x['comments']}

    def part(c):
        cid=c['canonical_id']
        x,cm=record(cid)
        new=set(c['new_ids'])
        assert new<=set(c['comment_ids'])<=comments[cid]
        start,end=c['body_span']
        original=x['body'][start:end]
        replies=[dict(fresh=i in new,body=cm[i]) for i in c['comment_ids']]
        evidence=dict(title=x['title'],body=original,comments=replies)
        raw=orjson.dumps(evidence).decode()
        if EMAIL.search(raw) or PHONE.search(raw) or overlaps(raw):return None
        if any(overlaps(t) for t in [original]+[z['body'] for z in replies] if '\n' in t or '"' in t):return None
        n=sum(len(cm[i]) for i in new) if replies else end-start
        metadata=dict(c,aliases=aliases[cid],topics=rec[cid]['topics'],fresh_chars=n,prior=rec[cid]['prior_articles'])
        return dict(meta=metadata,evidence=evidence)

    def stream():
        i=0
        for depth in sorted(passes):
            for c in passes[depth]:
                yield [c]
                i+=1
                if i%8==0 and pairs:yield pairs.pop()
        yield from pairs

    batch=[]
    counts=Counter()
    shard=0
    def flush():
        nonlocal shard
        path=folder/f'{shard:04}.jsonl'
        temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:
            for x in batch:f.write(orjson.dumps(x)+b'\n')
        checksum=digest(temp)
        if path.exists():
            assert digest(path)==checksum
        else:temp.replace(path)
        save(path.with_suffix('.json'),dict(shard=shard,sha256=checksum,rows=len(batch),release=V2.name,target=TARGET))
        print('shard',shard,len(batch),dict(counts),flush=True)
        batch.clear()
        shard+=1

    for cs in stream():
        parts=[part(c) for c in cs]
        if not all(parts):continue
        kind='synthesis' if len(cs)==2 else cs[0]['kind']
        sid=hashlib.sha256('|'.join(sorted(c['candidate_id'] for c in cs)).encode()).hexdigest()
        batch.append(dict(id=sid,kind=kind,parts=parts))
        counts[kind]+=1
        if len(batch)==SIZE:flush()
    if batch:flush()
    save(folder/'complete.json',dict(shards=shard,counts=counts,excluded=len(banned),pilot=len(done)))


if __name__=='__main__':
    prepare()
