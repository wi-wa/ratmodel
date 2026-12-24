"""Read committed results from the 36-visit export and optionally verify recent samples."""
import argparse
from contextlib import closing, ExitStack
from hashlib import sha256
import json
import sqlite3
import time

import orjson as j

from batch_plan import identity
from generate_corpus import discussion_chains
from qwen_articles import complete_article
from v2_36_inputs import RUN, V2, LOCAL, MODEL, CAP, WIDTH, TARGET, check, rows
from v2_36_ledger import manifest, sample
from v2_36_server import PORTS, receipt_path
from v2_inputs import encoder, overlaps, EMAIL, PHONE


def verify(db,limit):
    key,idx = manifest(RUN)
    check(db.execute('SELECT manifest FROM meta').fetchone()[0]==key, 'Ledger plan mismatch')
    locations = {cid:(s,pos,size) for s,group in idx.items() for cid,pos,size in group}
    data = db.execute('''SELECT jobs.* FROM jobs LEFT JOIN outbox ON id=job
        WHERE job IS NULL AND tokens IS NOT NULL ORDER BY id DESC LIMIT ?''',(limit,)).fetchall()
    targets = {r['parent'] for r in data}
    # The public restore compares every source file and the ordered index with the
    # checked-in manifest. Historical runs can additionally revisit local raw rows.
    restored = (RUN/'original.sqlite').is_file()
    if restored:
        reference = RUN.parents[1]/'generation_records/high_yield/manifest.json'
        check((RUN/'manifest.json').read_bytes() == reference.read_bytes(), 'Changed frozen manifest')
        meta = {}
    else:
        meta = {r['canonical_id']:r for r in rows('records.jsonl') if r['canonical_id'] in targets}
    seen = set()
    total = 0
    with ExitStack() as stack:
        out = stack.enter_context((RUN/'pretrain.jsonl').open('rb'))
        files = {}
        def read(path,pos,size):
            if path not in files:
                files[path] = stack.enter_context(path.open('rb'))
            files[path].seek(pos)
            return j.loads(files[path].read(size))
        for r in data:
            cid = r['parent']
            source,pos,size = locations[cid]
            original = read(RUN/'inputs'/f'{source}.jsonl',pos,size)
            out.seek(r['pos'])
            line = out.read(r['size'])
            check(sha256(line).digest()==r['line_sha'], 'Line checksum')
            check(line==sample(RUN,source,r['rank']).read_bytes(),'Sample differs')
            doc = j.loads(line)
            check(all(doc[k]==v for k,v in original.items()),'Prompt mismatch')
            check(doc['uid']==identity(doc,'article') and doc['generation_idx']==r['generation']
                  and doc['source']==r['source'] and doc['rank']==r['rank'],'Job identity')
            check(doc['model']==MODEL['model'] and doc['model_revision']==MODEL['model_revision']
                  and doc['response_model']==LOCAL['model'] and doc['reasoning_mode']=='off'
                  and doc['finish_reason']=='stop' and doc['replica_port'] in PORTS.values()
                  and doc['provider_message_id']==r['response'] and 1<=doc['visit_group_size']==r['width']<=WIDTH,
                  'Model or job settings')
            text = doc['text']
            check(complete_article(doc['model_output'])['text']==text,'Structural validation')
            check(sha256(text.encode()).digest()==r['text_sha'],'Text checksum')
            check(not (EMAIL.search(text) or PHONE.search(text) or overlaps(text)), 'Exclusion check')
            check(len(encoder().encode_ordinary(text))==r['tokens']==doc['tokens'], 'Token count')
            total += r['tokens']
            if cid in seen:
                continue
            seen.add(cid)
            if restored:
                check(original['record_id'] == cid and original['source'] == source, 'Source mismatch')
                continue
            m = meta[cid]
            row = read(V2/'sources'/f'{source}.jsonl',m['offset'],m['bytes'])
            check(row['id']==cid and not m['prior_articles'] and not m['excluded']
                  and not row['metadata']['held_out'],'Source eligibility')
            start,end = doc['body_span']
            user = j.loads(original['user_input'])
            chain = next(discussion_chains(row),[])
            check(row['title']==user['title'] and row['body'][start:end]==user['body']
                  and [c['body'] for c in chain]==user.get('comments',[])
                  and [c['id'] for c in chain]==doc['comment_ids'], 'Source or comment mismatch')
    return dict(articles=len(data),parents=len(seen),text_tokens=total)


def report(limit):
    status = j.loads((RUN/'status.json').read_bytes())
    gpus = status.get('gpus') or [status['gpu']]
    servers = {g:j.loads(receipt_path(g).read_bytes())['state'] for g in gpus}
    result = dict(state=status['state'],seconds_since_update=round(time.time()-status['time']),
                  servers=servers,gpus=gpus,target=TARGET,cap=CAP,
                  slots=status['slots'],metrics=status['metrics'])
    with closing(sqlite3.connect(f'file:{RUN}/ledger.sqlite?mode=ro',uri=True,timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        result.update(dict(db.execute('''SELECT count(*) requests,count(tokens) saved,
                coalesce(sum(tokens),0) text_tokens,count(error) failed,count(*)-count(finished) inflight
                FROM jobs''').fetchone()))
        result['awaiting_export'] = db.execute('SELECT count(*) FROM outbox').fetchone()[0]
        if limit:
            result['max_per_parent'] = db.execute('SELECT coalesce(max(n),0) FROM '
                '(SELECT count(tokens) n FROM jobs GROUP BY parent)').fetchone()[0]
            check(result['max_per_parent']<=CAP,'Cap exceeded')
            result['verified'] = verify(db,limit)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=int, metavar='N', default=0, help='Verify N recent exported articles')
    print(json.dumps(report(parser.parse_args().verify),indent=2))
