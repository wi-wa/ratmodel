"""Read-only replay of the V1 input selector on the frozen V2 assets. No requests."""
import sqlite3, json, argparse, multiprocessing as mp
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import orjson as j

from generate_corpus import eligible_records
from v2_inputs import V2, ROOT, digest, rows, validation, overlaps, EMAIL, PHONE
from v2_queue import held, PILOT, OUT

DEST = ROOT / 'outputs/v1-method-estimate'
weights = j.loads((ROOT/'configs/config.json').read_bytes())['run']['dialogue_source_weights']
templates = {p.stem:p.read_text() for p in (ROOT/'prompts').glob('*article.txt')}
contexts = j.loads((ROOT/'prompts/story_contexts.json').read_bytes())

def prepare():
    global banned, prior, v1, available, ready
    ready = j.loads((V2/'READY.json').read_bytes())
    for name in ['aliases.jsonl','records.jsonl','candidates.jsonl','semantic_review.jsonl','related.jsonl']:
        assert digest(V2/name)==ready['sha256'][name]
    assert digest(PILOT/'excluded.json')=='815805a39e2d6f680dff60cef6a2f13f5a6e4647498d51dadc1f3ecd2a6fc5a8'
    banned = set(j.loads((PILOT/'excluded.json').read_bytes()))
    with closing(sqlite3.connect(f'file:{V2.parent}/history.sqlite?mode=ro&immutable=1',uri=True)) as hist:
        declined = set(hist.execute('SELECT source,id FROM declined'))
    v1=set()
    lookup={}
    for a in rows('aliases.jsonl'):
        key=a['source'],a['id']
        cid=a['canonical_id']
        lookup[key]=cid
        if a['version']==1:v1.add(cid)
        if key in declined or held(*key):banned.add(cid)
    edges=[(p['left'],p['right']) for p in rows('semantic_review.jsonl')]
    edges.extend((lookup[tuple(p['left'])],lookup[tuple(p['right'])]) for p in rows('related.jsonl'))
    while True:
        before=len(banned)
        for a,b in edges:
            if a in banned or b in banned:banned.update((a,b))
        if len(banned)==before:break
    del lookup, edges
    prior={r['canonical_id']:(r['prior_articles'],r['quality']=='candidate' and not r['excluded'],r['priority']) for r in rows('records.jsonl')}
    assert sum(v[0] for v in prior.values())==ready['history']['pretrain']
    available={c['canonical_id'] for c in rows('candidates.jsonl') if not c['held_out']}
    print('parents',len(prior),'historical parents',len(v1),'excluded',len(banned),'validation',len(validation()),flush=True)

def scan(path):
    assert digest(path)==ready['sha256']['sources/'+path.name]
    s=path.stem
    counts=Counter()
    eligible=[]
    for row in eligible_records(path,templates,contexts,('article',)):
        counts['old_selector']+=1
        cid=row['record_id']
        used,screened,priority=prior[cid]
        if cid in banned:
            counts['excluded_split']+=1
            continue
        text=row['user_input']
        if EMAIL.search(text) or PHONE.search(text):
            counts['excluded_contact']+=1
            continue
        obj=j.loads(text)
        if overlaps(text) or any(overlaps(t) for t in [obj['body']]+obj.get('comments',[]) if '\n' in t or '"' in t):
            counts['excluded_overlap']+=1
            continue
        counts['clean']+=1
        if screened:counts['screened']+=1
        if screened and cid in available: counts['active']+=1
        if not used:counts['unused']+=1
        if cid not in v1:counts['new']+=1
        eligible.append([cid,s,used,screened,priority,cid in available,cid in v1,len(text),len(row['comment_ids'])])
    return s,counts,eligible

def main():
    DEST.mkdir(exist_ok=True,parents=True)
    prepare()
    files=sorted((V2/'sources').glob('*.jsonl'),key=lambda p:-p.stat().st_size)
    assert len(files)==len([k for k in ready['sha256'] if k.startswith('sources/')])
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('fork')) as pool:
        futures=[pool.submit(scan,p) for p in files]
        total=Counter()
        with (DEST/'counts.jsonl.tmp').open('wb') as f:
            for i,job in enumerate(futures,1):
                name,counts,eligible=job.result()
                total.update(counts)
                f.write(j.dumps([name,counts,eligible])+b'\n')
                if i<6 or i%20==0:print(i,name,counts,flush=True)
    (DEST/'counts.jsonl.tmp').replace(DEST/'counts.jsonl')
    print('Total',total,flush=True)

if __name__=='__main__':main()
