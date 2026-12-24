"""Resumable per-parent visits, exact article counts and an independent V1-style export."""
from collections import Counter, deque
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import time

import orjson as j

from article_rotation import REFUSAL
from batch_plan import identity
from generate_articles import article_line
from generate_corpus import round_robin_sources
from v2_36_inputs import (RUN, V2, TARGET, CAP, WIDTH, MODEL, EXPECTED, READY_SHA,
                          SELECTION_SHA, check, digest)
from v2_inputs import EMAIL, PHONE, encoder, overlaps
from v2_queue import PILOT

BLOCK = (REFUSAL, 'Input exceeds model context')
SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS meta(manifest TEXT PRIMARY KEY, created REAL);
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY, parent TEXT NOT NULL, source TEXT NOT NULL, rank INTEGER NOT NULL,
  generation INTEGER NOT NULL, width INTEGER NOT NULL, started REAL NOT NULL, finished REAL,
  error TEXT, tokens INTEGER, pos INTEGER, size INTEGER, line_sha BLOB,
  text_sha BLOB UNIQUE, response TEXT UNIQUE, output_tokens INTEGER,
  UNIQUE(parent,generation), UNIQUE(source,rank));
CREATE TABLE IF NOT EXISTS outbox(job INTEGER PRIMARY KEY, line BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS active ON jobs(id) WHERE finished IS NULL;
"""


def manifest(root):
    path = root/'manifest.json'
    info = j.loads(path.read_bytes())
    for key, value in dict(release=V2.name,ready_sha=READY_SHA,selection_sha=SELECTION_SHA,
            target=TARGET,cap=CAP,width=WIDTH,model=MODEL['model'],revision=MODEL['model_revision'],
            parents=EXPECTED,slots=EXPECTED*CAP,sources=81).items():
        check(info[key]==value,'Plan changed: '+key)
    check(digest(root/'index.json')==info['index_sha'], 'Changed index')
    index = j.loads((root/'index.json').read_bytes())
    check(len(index)==info['sources'] and index.keys()==info['sha256'].keys(), 'Source mismatch')
    for s, value in info['sha256'].items():
        check(digest(root/'inputs'/f'{s}.jsonl')==value,'Changed input '+s)
    return digest(path), index


def sample(root,source,rank):
    return root/'samples'/source/'article'/f'{rank}.json'


def sync_file(f):
    f.flush()
    os.fsync(f.fileno())


class Store(ExitStack):
    def __init__(self, root=RUN):
        super().__init__()
        self.root = root
        key, index = manifest(root)
        self.inputs = {}
        self.parents = {}
        for s, rows in index.items():
            self.inputs[s] = self.enter_context((root/'inputs'/f'{s}.jsonl').open('rb'))
            for cid, pos, size in rows:
                self.parents[cid] = (s,pos,size)
        check(len(self.parents)==EXPECTED,'Duplicate or missing parents')
        self.db = db = sqlite3.connect(root/'ledger.sqlite', timeout=60)
        self.callback(db.close)
        prior = root/'original.sqlite'
        if not prior.is_file():
            prior = PILOT/'prior.sqlite'
        self.prior = sqlite3.connect(prior.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        self.callback(self.prior.close)
        db.executescript(SCHEMA)
        with db:
            if not db.execute('SELECT 1 FROM meta').fetchone():
                db.execute('INSERT INTO meta VALUES(?,?)',(key,time.time()))
            recorded,self.created = db.execute('SELECT manifest,created FROM meta').fetchone()
            check(recorded==key,'Cannot resume a different plan')
        self.export = self.enter_context((root/'pretrain.jsonl').open('a+b'))
        self.flush()
        with db:
            db.execute("UPDATE jobs SET error='Interrupted before durable response',finished=? "
                       "WHERE finished IS NULL",(time.time(),))
        self.ranks = Counter(dict(db.execute('SELECT source,max(rank) FROM jobs GROUP BY source')))
        self.tried, self.counts, self.blocked = Counter(), Counter(), set()
        for cid,n,saved,blocked in db.execute(
            'SELECT parent,max(generation),count(tokens),max(error IN (?,?)) FROM jobs GROUP BY parent',BLOCK):
            check(cid in self.parents and saved<=CAP,'Ledger and parents disagree')
            self.tried[cid],self.counts[cid] = n,saved
            if blocked:
                self.blocked.add(cid)
        self.saved,self.tokens,self.boundary = db.execute(
            'SELECT count(tokens),coalesce(sum(tokens),0),coalesce(sum(size),0) FROM jobs').fetchone()
        check(self.export.seek(0,2)==self.boundary,'Unexpected export boundary')
        self.errors = Counter(dict(db.execute('SELECT error,count(*) FROM jobs WHERE error IS NOT NULL GROUP BY error')))
        paths = [Path(f'{s}.jsonl') for s in sorted(index)]
        def parents(path):
            for row in index[path.stem]:
                yield row[0]
        order = round_robin_sources(paths,parents)
        self.queue = deque(sorted((c for c in order if self.eligible(c)),key=lambda c:self.tried[c]//WIDTH))
        self.active = Counter()

    def eligible(self,cid):
        return self.counts[cid]<CAP and cid not in self.blocked and self.tried[cid]<CAP*2

    def reserve(self,room):
        jobs = []
        with self.db:
            while self.queue:
                cid = self.queue[0]
                width = min(WIDTH,CAP-self.counts[cid],CAP*2-self.tried[cid])
                if width>room:
                    break
                self.queue.popleft()
                check(self.eligible(cid) and not self.active[cid] and width>0,'Duplicate reservation')
                s,pos,size = self.parents[cid]
                f = self.inputs[s]
                f.seek(pos)
                row = j.loads(f.read(size))
                check(row['source']==s and row['record_id']==cid,'Incorrect source offset')
                for _ in range(width):
                    self.tried[cid] += 1
                    self.ranks[s] += 1
                    doc = dict(row,rank=self.ranks[s],generation_idx=self.tried[cid],visit_group_size=width)
                    doc['uid'] = identity(doc,'article')
                    job = self.db.execute('INSERT INTO jobs(parent,source,rank,generation,width,started) '
                        'VALUES(?,?,?,?,?,?)',(cid,s,doc['rank'],doc['generation_idx'],width,time.time())).lastrowid
                    jobs.append((job,doc))
                self.active[cid] = width
                room -= width
        return jobs

    def flush(self):
        # An accepted line and its position are committed together. Replay a torn
        # append from the SQLite outbox without touching any committed prefix.
        todo = self.db.execute('SELECT id,source,rank,pos,line FROM jobs JOIN outbox ON id=job ORDER BY pos').fetchall()
        if not todo:
            return
        f = self.export
        for job,s,rank,pos,line in todo:
            end = f.seek(0,2)
            check(end>=pos,'Missing committed export prefix')
            f.seek(pos)
            before = f.read(len(line))
            check(line.startswith(before),'Unrecognized bytes after checkpoint')
            if len(before)<len(line):
                f.seek(0,2)
                f.write(line[len(before):])
            path = sample(self.root,s,rank)
            if path.exists():
                check(path.read_bytes()==line,'Sample path already occupied')
            else:
                path.parent.mkdir(exist_ok=True,parents=True)
                tmp = path.with_suffix('.tmp')
                with tmp.open('wb') as h:
                    h.write(line)
                    sync_file(h)
                tmp.replace(path)
        sync_file(f)
        with self.db:
            self.db.executemany('DELETE FROM outbox WHERE job=?',[(r[0],) for r in todo])

    def save(self,job,cid,doc):
        if self.tokens>=TARGET:
            return 'Target already reached'
        if cid in self.blocked:
            return 'Parent withdrawn'
        text = doc['text']
        try:
            h = sha256(text.encode()).digest()
            if EMAIL.search(text) or PHONE.search(text) or overlaps(text):
                return 'Contact or validation overlap'
            if (self.db.execute('SELECT 1 FROM jobs WHERE text_sha=?',(h,)).fetchone() or
                self.prior.execute('SELECT 1 FROM old WHERE digest=?',(h,)).fetchone()):
                return 'Exact duplicate'
            n = len(encoder().encode_ordinary(text))
            doc['tokens'] = n
            line = article_line(doc)
        except UnicodeEncodeError:
            return 'Invalid Unicode'
        check(doc['record_id']==cid and self.counts[cid]<CAP and n>0, 'Invalid save')
        count = self.db.execute('UPDATE jobs SET finished=?,tokens=?,pos=?,size=?,line_sha=?,text_sha=?,'
            'response=?,output_tokens=? WHERE id=? AND parent=? AND finished IS NULL',
            (time.time(),n,self.boundary,len(line),sha256(line).digest(),h,doc['provider_message_id'],
             doc['usage']['completion_tokens'],job,cid)).rowcount
        check(count==1,'Lost job ownership')
        self.db.execute('INSERT INTO outbox VALUES(?,?)',(job,line))
        self.boundary += len(line)
        self.tokens += n
        self.saved += 1
        self.counts[cid] += 1
        return None

    def finish(self,results):
        with self.db:
            for job,cid,state,data in results:
                error = self.save(job,cid,data) if state=='saved' else data
                if error is not None:
                    if error in BLOCK:
                        self.blocked.add(cid)
                    self.errors[error] += 1
                    changed = self.db.execute('UPDATE jobs SET finished=?,error=? WHERE id=? '
                        'AND parent=? AND finished IS NULL',(time.time(),error,job,cid)).rowcount
                    check(changed==1,'Lost failure ownership')
                self.active[cid] -= 1
                if not self.active[cid]:
                    del self.active[cid]
                    if self.eligible(cid):
                        self.queue.append(cid)
        self.flush()
