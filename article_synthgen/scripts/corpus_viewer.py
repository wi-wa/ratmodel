"""Publish a small random-access index of the committed corpus exports."""
from contextlib import closing
import fcntl
import hashlib
import json
import os
import sqlite3
import time

from batch_plan import EXPORT, OUT, STORE

PAGE_SIZE = 1024


def reasoning(doc):
    for key in ('reasoning_mode', 'effort_level'):
        if doc.get(key):
            return str(doc[key])
    flag = doc.get('enable_thinking')
    return {True: 'on', False: 'off'}.get(flag, 'unrecorded')


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as stream:
        json.dump(value, stream, separators=(',', ':'), ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def sync_dir(folder):
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def update(db, exports, folder, progress=None):
    folder.mkdir(exist_ok=True)
    pages = folder/'pages'
    pages.mkdir(exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog = folder/'catalog.json'
        state = json.loads(catalog.read_bytes()) if catalog.exists() else dict(
            page_size=PAGE_SIZE, offsets={k:0 for k in exports}, buckets={})
        buckets = state['buckets']
        ends = {k:int(v) for k,v in db.execute("SELECT key,value FROM meta WHERE key IN ('article','dialogue')")}
        dirty = {}
        keys = {}
        for kind, path in exports.items():
            offset, end = state['offsets'][kind], ends[kind]
            if end < offset:
                raise ValueError(f'Committed {kind} export shrank; rebuild the viewer index')
            if end == offset:
                continue
            with path.open('rb') as src:
                src.seek(offset)
                while src.tell() < end:
                    line = src.readline()
                    if not line or src.tell()>end:
                        raise ValueError(f'Invalid committed boundary in {kind} export')
                    doc = json.loads(line)
                    source, model, mode = doc['source'], doc.get('model') or 'unrecorded', reasoning(doc)
                    group = (source,kind,model,mode)
                    if group not in keys:
                        keys[group] = hashlib.sha256(json.dumps(group).encode()).hexdigest()[:24]
                    key = keys[group]
                    bucket = buckets.setdefault(key, dict(source=source, kind=kind, model=model,
                                                           reasoning=mode, count=0, chars=0))
                    page, position = divmod(bucket['count'], PAGE_SIZE)
                    dest = pages/f'{key}-{page}.json'
                    if dest not in dirty:
                        # A crash may have published page entries past the last committed catalog.
                        ranks = json.loads(dest.read_bytes())[:position] if position else []
                        if len(ranks) != position:
                            raise ValueError(f'Missing ranks in {dest}')
                        dirty[dest] = ranks
                    dirty[dest].append(doc['rank'])
                    bucket['count'] += 1
                    bucket['chars'] += (len(doc['text']) if kind=='article' else
                                        sum(len(m['content']) for m in doc['messages']))
            state['offsets'][kind] = end
        for dest, ranks in dirty.items():
            write_json(dest, ranks)
        if dirty:
            sync_dir(pages)
        if progress is not None:
            state['progress'] = progress
        state['updated'] = int(time.time())
        write_json(catalog,state)
        sync_dir(folder)
        return state


def from_summaries():
    article = json.loads((OUT/'article_summary.json').read_bytes())
    return dict(state=article['state'], model=article['model'], failed=len(article['failed']),
                targets={s:g['target'] for s,g in article['sources'].items()})


if __name__=='__main__':
    with closing(sqlite3.connect(f'file:{STORE}/batch.sqlite3?mode=ro',uri=True)) as db:
        state = update(db, EXPORT, OUT/'viewer', from_summaries())
    print('Indexed',sum(b['count'] for b in state['buckets'].values()),'samples',flush=True)
