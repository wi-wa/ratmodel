"""Build the frozen 2x pilot sample. No writes to either source release or V1."""
import base64
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import os
import random
import re
import sqlite3
import subprocess

import numpy as np
import orjson
import tiktoken

from pathlib import Path
from v2_prior import V2, RUN, ROOT

RESTORED = ROOT / 'outputs/mix_v3_tok32k'
TRAIN = Path(os.environ.get('RATMODEL_VALIDATION', RESTORED if RESTORED.exists() else
                            ROOT.parent / 'train/data/mix_v3_tok32k'))
TARGET = 4_724_997_234
DATA_PY = os.environ.get('RATMODEL_DATA_PYTHON', 'python3')
WORD = re.compile('[a-z0-9]+')
EMAIL = re.compile(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}')
PHONE = re.compile(r'(?<!\d)\+\d{1,3}[ -](?:\d[ ()-]*){8,13}\d\b')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@lru_cache
def encoder():
    path = TRAIN/'tokenizer.json'
    assert digest(path)=='1077325f6221991895e703418dbc0787a7fb5488a6623807830e588ee4aa10cc'
    spec = orjson.loads(path.read_bytes())
    return tiktoken.Encoding(name='corpus', pat_str=spec['pattern'],
        mergeable_ranks={base64.b64decode(t): i for i,t in enumerate(spec['tokens'])},
        special_tokens={**spec['special'], '<|endoftext|>':spec['eos']}, explicit_n_vocab=32768)


def grams(text):
    words = WORD.findall(text.lower())
    for i in range(len(words)-12):
        yield ' '.join(words[i:i+13])


class FrozenGrams(frozenset):
    """Test the same lowercase ASCII 13-word grams without distributing validation text."""
    def isdisjoint(self, words):
        return super().isdisjoint(hashlib.sha256(w.encode('ascii')).digest() for w in words)


def load_validation(folder, enc):
    frozen = folder/'heldout-13grams.sha256.bin'
    if frozen.is_file():
        data = frozen.read_bytes()
        if hashlib.sha256(data).hexdigest() != '2247d74b724de2f1cae088a2ac475fab58e44f11acae086ab8e7027f4a2c254a':
            raise ValueError('Changed validation fingerprints')
        return FrozenGrams(data[i:i+32] for i in range(0, len(data), 32))
    result = set()
    for name in ['lesswrong','scott']:
        tok = np.fromfile(folder/f'val_{name}_tokens.bin',dtype='<u2')
        offsets = np.load(folder/f'val_{name}_offsets.npy')
        for start,end in zip(offsets, offsets[1:]):
            part = tok[start:end]
            result.update(grams(enc.decode(part[part<32759].tolist())))
    assert len(result)>10000
    return result


@lru_cache
def validation():
    return load_validation(TRAIN, encoder())


def overlaps(text):
    return not validation().isdisjoint(grams(text))


def rows(name):
    with (V2/name).open('rb') as f:
        yield from map(orjson.loads, f)


def neighbors():
    # Query the frozen CPU index, never change it. Similarity only proposes a comparison.
    code = """
import numpy as np, orjson, sys
from usearch.index import Index
labels=orjson.loads(open('semantic_ids.json','rb').read())
idx=Index.restore('semantic.usearch',view=True)
ids=np.random.default_rng(42).permutation(len(labels))[:20000]
for a in np.array_split(ids,40):
    hits=idx.search(np.asarray(idx.get(a.astype(np.uint64)),dtype='float32'),count=8,threads=4)
    for i,keys,dist in zip(a,hits.keys,hits.distances):
        for j,d in zip(keys,dist):
            if .12 < d < .40:print(labels[i],labels[j])
"""
    raw = subprocess.check_output([DATA_PY,'-c',code],cwd=V2)
    for line in raw.decode().splitlines():
        yield line.split()


def build():
    os.umask(0o077)
    dest = RUN/'inputs.jsonl'
    if dest.exists():
        raise FileExistsError('Sample already created')
    rng = random.Random(20261219)
    ready = orjson.loads((V2/'READY.json').read_bytes())
    for name in ['aliases.jsonl','records.jsonl','candidates.jsonl','citations.jsonl',
                 'comment_map.jsonl','semantic_ids.json','semantic.usearch','semantic_review.jsonl']:
        assert digest(V2/name)==ready['sha256'][name],name
    # Canonical IDs of historical article validation records and held-out overlaps from the 2x audit.
    assert digest(RUN/'excluded.json')=='815805a39e2d6f680dff60cef6a2f13f5a6e4647498d51dadc1f3ecd2a6fc5a8'
    banned=set(orjson.loads((RUN/'excluded.json').read_bytes()))
    aliases=defaultdict(list)
    hist = sqlite3.connect(f'file:{V2.parent}/history.sqlite?mode=ro&immutable=1',uri=True)
    declined=set(hist.execute('select source,id from declined'))
    hist.close()
    for a in rows('aliases.jsonl'):
        key=a['source'],a['id']
        cid=a['canonical_id']
        aliases[cid].append(key)
        if key in declined:
            banned.add(cid)
    held=set()
    for c in rows('candidates.jsonl'):
        if c['held_out']:
            held.add(c['canonical_id'])
    banned |= held
    # Quarantine unresolved near matches across the split.
    extra=set()
    for pair in rows('semantic_review.jsonl'):
        if {pair['left'],pair['right']} & banned:
            extra.update([pair['left'],pair['right']])
    banned |= extra
    rec={r['canonical_id']:r for r in rows('records.jsonl')}
    groups=defaultdict(list)
    branches=defaultdict(list)
    docs={}
    for c in rows('candidates.jsonl'):
        cid=c['canonical_id']
        r=rec[cid]
        if cid in banned or 'provider_declined' in r['excluded']:continue
        kind=c['kind']
        if r['quality']=='review':
            if r['excluded']!=['announcement'] or not c['new_ids']:continue
            kind='reserve'
        elif kind in ('standalone','shortform'):kind='single'
        elif kind=='branch':branches[cid].append(c)
        elif kind=='document' and c['body_span'][0]==0 and c['body_span'][1]>=2000:docs[cid]=c
        groups[kind].append(c)
    print('Available', {k:len(v) for k,v in groups.items()},flush=True)

    @lru_cache(None)
    def source_file(s):
        name=f'sources/{s}.jsonl'
        assert digest(V2/name)==ready['sha256'][name]
        return (V2/name).open('rb')

    @lru_cache(32)
    def record(cid):
        r=rec[cid]
        f=source_file(r['source'])
        f.seek(r['offset'])
        x=orjson.loads(f.read(r['bytes']))
        assert x['id']==cid and not x['metadata']['held_out'] and cid not in banned
        return x

    def materialize(c):
        cid=c['canonical_id']
        x=record(cid)
        start,end=c['body_span']
        comments={i['id']:i for i in x['comments']}
        new=set(c['new_ids'])
        parts=[dict(fresh=i in new,body=comments[i]['body']) for i in c['comment_ids']]
        user=dict(title=x['title'],body=x['body'][start:end],comments=parts)
        n=sum(len(i['body']) for i in parts if i['fresh']) if parts else end-start
        raw=orjson.dumps(user).decode()
        if overlaps(raw) or EMAIL.search(raw) or PHONE.search(raw):return None
        return dict(meta=dict(c,aliases=aliases[cid],topics=rec[cid]['topics'],fresh_chars=n,
                              prior=rec[cid]['prior_articles']),evidence=user)

    samples=[]
    used=set()
    def add(kind,parts):
        samples.append(dict(id=f'{kind}-{len(samples):04}',kind=kind,parts=parts))
        used.update(x['meta']['canonical_id'] for x in parts)

    # Randomize candidates within type. Spread selection across source, topic, prior coverage
    # and size strata and limit the initial sample to one input per parent.
    for kind,count in [('tail',100),('reserve',100),('single',200),('branch',1000),('document',600)]:
        pool=groups[kind]
        rng.shuffle(pool)
        strata=defaultdict(list)
        for c in pool:
            r=rec[c['canonical_id']]
            size=len(c['new_ids']) if c['new_ids'] else (c['body_span'][1]-c['body_span'][0])//4000
            strata[c['source'],tuple(r['topics']),bool(r['prior_articles']),min(size,4)].append(c)
        picks=[]
        for bucket in strata.values():
            shift=rng.random()
            picks.extend(((i+shift)/len(bucket),c) for i,c in enumerate(bucket))
        picks.sort(key=lambda v:v[0])
        for _,c in picks:
            if c['canonical_id'] in used:continue
            item=materialize(c)
            if not item:continue
            add(kind,[item])
            count-=1
            if not count:break
        assert count==0
    busy=sorted([x for x in samples if x['kind']=='branch'],
                key=lambda x:-len(branches[x['parts'][0]['meta']['canonical_id']]))
    for x in busy:
        m=x['parts'][0]['meta']
        for c in branches[m['canonical_id']]:
            if c['candidate_id']==m['candidate_id']:continue
            item=materialize(c)
            if item:
                add('sibling',[item])
                samples[-1]['paired_with']=x['id']
                break
        if len(samples)==2100:break
    assert len(samples)==2100
    for x in rng.sample([s for s in samples if s['kind'] not in ('reserve','sibling')],200):
        x['baseline']=True
    for x in rng.sample([s for s in samples if s['kind'] not in ('reserve','sibling')
                         and s['parts'][0]['meta']['fresh_chars']>=4000],300):
        x['second']=True
    links=[(l['citing_id'],l['cited_id']) for l in rows('citations.jsonl')]
    rng.shuffle(links)
    for relation,proposals in [('citation',links),('neighbor',neighbors())]:
        for a,b in proposals:
            if a==b or a in used or b in used or a not in docs or b not in docs:continue
            if rec[a]['source']==rec[b]['source'] and relation=='neighbor':continue
            pair=[materialize(docs[a]),materialize(docs[b])]
            if not all(pair):continue
            add('synthesis',pair)
            samples[-1]['relation']=relation
            if len(samples)==2600 or (relation=='citation' and len(samples)==2350):break
    assert len(samples)==2600,len(samples)
    selected={m['meta']['canonical_id'] for x in samples for m in x['parts']}
    maps=defaultdict(set)
    for r in rows('comment_map.jsonl'):
        if r['canonical_id'] in selected:
            maps[r['canonical_id']].update(r['comments'].values())
    for x in samples:
        for part in x['parts']:
            m=part['meta']
            assert set(m['new_ids'])<=set(m['comment_ids'])<=maps[m['canonical_id']]
            assert not m['held_out'] and m['canonical_id'] not in banned
    rng.shuffle(samples)
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        for x in samples:f.write(orjson.dumps(x)+b'\n')
    info=dict(target=TARGET,release=V2.name,counts=Counter(x['kind'] for x in samples),
              comparisons=Counter(x['relation'] for x in samples if 'relation' in x),
              parents=len(used),excluded=len(banned),sha256=digest(tmp),
              baseline=sum('baseline' in x for x in samples),second=sum('second' in x for x in samples))
    print(info,flush=True)
    (RUN/'sample.json').write_bytes(orjson.dumps(info,option=orjson.OPT_INDENT_2))
    tmp.replace(dest)


if __name__=='__main__':
    build()
