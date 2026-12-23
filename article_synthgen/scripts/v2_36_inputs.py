"""Build the frozen set of 86,194 new parents selected in the V1-method estimate."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import os
from pathlib import Path

import orjson as j

from generate_corpus import eligible_records
from v2_inputs import ROOT, V2, TARGET, digest, rows, EMAIL, PHONE, overlaps, validation
from v2_queue import held, save

RUN = ROOT/'outputs/qwen4-v2-36'
SELECTION = ROOT/'outputs/v1-method-estimate/counts.jsonl'
CAP = 36
WIDTH = 8
EXPECTED = 86194
READY_SHA = 'f2baf3213dbf68a26783d0d2fbeafa2d1ce9972d38237cf76eef64a07ab9f648'
SELECTION_SHA = 'f7db2e7f39908c368b48a715c671843f0e8a25fc73f199aa2f74efaf64b5e9c0'
CFG = j.loads((ROOT/'configs/config.json').read_bytes())
MODEL, LOCAL = CFG['run'], CFG['local_articles']
PROMPTS = {p.stem:p.read_text() for p in (ROOT/'prompts').glob('*article.txt')}
CONTEXTS = j.loads((ROOT/'prompts/story_contexts.json').read_bytes())


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def build_source(args):
    src, selected, checksum = args
    path = V2/'sources'/f'{src}.jsonl'
    check(digest(path)==checksum, f'Changed source {src}')
    tmp = RUN/'inputs'/f'{src}.tmp'
    index = []
    with tmp.open('wb') as f:
        for row in eligible_records(path, PROMPTS, CONTEXTS, ('article',)):
            cid = row['record_id']
            if cid not in selected:
                continue
            nchars, ncomments = selected.pop(cid)
            raw = row['user_input']
            check(len(raw)==nchars and len(row['comment_ids'])==ncomments, 'Changed selection')
            obj = j.loads(raw)
            check(not (EMAIL.search(raw) or PHONE.search(raw) or overlaps(raw)), 'Input exclusion')
            for text in [obj['body'], *obj.get('comments',[])]:
                if '\n' in text or '"' in text:
                    check(not overlaps(text), 'Input overlap')
            row['system_prompt'] = row.pop('system_prompts')['article']
            row['release'] = V2.name
            row['input_rank'] = row.pop('rank')
            row.pop('generation_idx')
            line = j.dumps(row)+b'\n'
            index.append((cid, f.tell(), len(line)))
            f.write(line)
        f.flush()
        os.fsync(f.fileno())
    check(not selected, f'Unmatched inputs in {src}')
    tmp.replace(tmp.with_suffix('.jsonl'))
    return src, index, digest(tmp.with_suffix('.jsonl'))


def prepare():
    RUN.mkdir(mode=0o700,exist_ok=True)
    with (RUN/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/'manifest.json').is_file():
            return
        check(not (RUN/'ledger.sqlite').exists(), 'Missing manifest for an existing run')
        check(digest(V2/'READY.json')==READY_SHA and digest(SELECTION)==SELECTION_SHA, 'Snapshot changed')
        ready = j.loads((V2/'READY.json').read_bytes())
        for name in ('records.jsonl','aliases.jsonl'):
            check(digest(V2/name)==ready['sha256'][name], 'Release checksum mismatch')
        choices = {}
        with SELECTION.open('rb') as f:
            for src, _, group in map(j.loads,f):
                for cid, name, prior, screened, _, candidate, v1, nc, nr in group:
                    if v1 or not screened:
                        continue
                    check(src==name and not prior and candidate and cid not in choices, 'Invalid parent')
                    choices[cid] = (src,nc,nr)
        check(len(choices)==EXPECTED, 'Selection count changed')
        for a in rows('aliases.jsonl'):
            if a['canonical_id'] in choices:
                check(a['version']==2 and not held(a['source'],a['id']), 'Historical alias or holdout')
        groups = {}
        for r in rows('records.jsonl'):
            cid = r['canonical_id']
            if cid in choices:
                src,nc,nr = choices.pop(cid)
                check(r['source']==src and not r['prior_articles'] and not r['excluded']
                      and r['quality']=='candidate', 'Record was excluded')
                groups.setdefault(src,{})[cid] = (nc,nr)
        check(not choices and len(groups)==81, 'Incomplete parent set')
        (RUN/'inputs').mkdir(exist_ok=True)
        jobs = [(s,g,ready['sha256'][f'sources/{s}.jsonl']) for s,g in groups.items()]
        jobs.sort(key=lambda a:-sum(n for n,_ in a[1].values()))
        validation()
        print(f'Preparing {EXPECTED:,} records from {len(groups)} sources', flush=True)
        hashes = {}
        idx = {}
        with ProcessPoolExecutor(max_workers=6) as pool:
            for s, entries, sha in pool.map(build_source,jobs):
                hashes[s] = sha
                idx[s] = entries
                print(s,len(entries),flush=True)
        check(sum(map(len,idx.values()))==EXPECTED, 'Parent count mismatch')
        p = RUN/'index.json'
        p.write_bytes(j.dumps(idx))
        save(RUN/'manifest.json',dict(release=V2.name,ready_sha=READY_SHA,selection_sha=SELECTION_SHA,
            model=MODEL['model'],revision=MODEL['model_revision'],target=TARGET,cap=CAP,width=WIDTH,
            parents=EXPECTED,slots=EXPECTED*CAP,sources=len(idx),index_sha=digest(p),sha256=hashes))
        print('Ready',EXPECTED,EXPECTED*CAP,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    prepare()
