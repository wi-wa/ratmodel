"""Read-only scan of V1 to index previous article leads and exact text for the V2 pilot."""
import hashlib
import sqlite3
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/qwen4-2x-20261219'
V2 = ROOT.parent / 'data_collection/corpus_v2/20261218-r2'


def build():
    if (RUN / 'prior.sqlite').exists():
        return
    ids = {(x['source'], x['id']):x['canonical_id'] for x in
           map(orjson.loads, (V2 / 'aliases.jsonl').open('rb')) if x['version']==1}
    tmp = RUN / 'prior.partial'
    db = sqlite3.connect(tmp)
    db.executescript("""
    PRAGMA journal_mode=OFF;
    PRAGMA synchronous=OFF;
    PRAGMA cache_size=-512000;
    DROP TABLE IF EXISTS old;
    DROP TABLE IF EXISTS leads;
    CREATE TABLE old(id INTEGER PRIMARY KEY, parent TEXT, offset INTEGER, size INTEGER, digest BLOB);
    CREATE VIRTUAL TABLE leads USING fts5(lead,detail=none,columnsize=0);
    """)
    sha = hashlib.sha256()
    off = 0
    with (ROOT/'outputs/corpus/pretrain.jsonl').open('rb') as f:
        for i, line in enumerate(f,1):
            sha.update(line)
            x = orjson.loads(line)
            body = x['text'].strip()
            db.execute('INSERT INTO old VALUES(?,?,?,?,?)',
                       (i, ids[x['source'], str(x['record_id'])], off, len(line),
                        hashlib.sha256(body.encode()).digest()))
            db.execute('INSERT INTO leads(rowid,lead) VALUES(?,?)', (i,body[:650]))
            off += len(line)
            if i % 50000 == 0:
                db.commit()
                print(i, flush=True)
    assert i==1299800 and sha.hexdigest()=='0db39dfd569d43898480226761f2d629f24e0860061c1c9292d1e74a9244ef61'
    db.executescript('CREATE INDEX parent ON old(parent); CREATE UNIQUE INDEX exact ON old(digest);')
    db.close()
    tmp.replace(RUN / 'prior.sqlite')
    print('Verified and indexed',i,flush=True)


if __name__ == '__main__':
    build()
