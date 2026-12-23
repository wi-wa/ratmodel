"""Schedule one visit per available source, with cumulative per-record article caps."""
from collections import Counter, defaultdict, deque
from itertools import chain
import json

from batch_plan import ROOT, identity, path
from generate_corpus import eligible_records, round_robin_sources

SIGNATURE_KEY = 'article_rotation_success_weights'
REFUSAL = 'Stop reason refusal'


def signature(weights):
    return json.dumps(weights, sort_keys=True, separators=(',', ':'))


def job_prefix(row):
    # Long prompts are identical on every visit to one record. Encode them once,
    # retaining the full historical job schema for all other ledger readers.
    doc = {k:v for k,v in row.items() if k not in ('rank', 'generation_idx')}
    if 'system_prompts' in doc:
        doc['system_prompt'] = doc.pop('system_prompts')['article']
    return json.dumps(doc,ensure_ascii=False)[:-1] + ','


def add_job(db, row, run, uid, rank, prefix=None):
    if path(row['source'], 'article', rank).exists():
        raise RuntimeError(f"Unindexed article sample at {row['source']}/{rank}")
    data = (prefix or job_prefix(row)) + f'"rank":{rank},"generation_idx":{row["generation_idx"]}' + '}'
    provider = 'local-vllm' if run.get('corpus_mode') == 'local_qwen_articles' else 'anthropic'
    return db.execute('INSERT INTO jobs(uid,kind,source,rank,record,model,provider,effort,data) '
                      "VALUES(?,'article',?,?,?,?,?,?,?)",
                      (uid,row['source'],rank,str(row['record_id']),run['model'],provider,
                       run['effort_level'],data)).lastrowid


def last_dispatched(db, fallback=''):
    row = db.execute('SELECT j.source FROM article_dispatch d JOIN jobs j ON j.id=d.job '
                     'ORDER BY d.turn DESC LIMIT 1').fetchone()
    return row[0] if row else fallback


def build_rotation(db, run, needed):
    weights = run['dialogue_source_weights']
    files = sorted((ROOT/'raw_data').glob('*.jsonl'))
    if weights.keys() - {p.stem for p in files} or any(type(w) != int or w < 1 for w in weights.values()):
        raise ValueError('Invalid source weights')
    templates = {p.stem:p.read_text() for p in (ROOT/'prompts').glob('*article.txt')}
    contexts = json.loads((ROOT/'prompts/story_contexts.json').read_text())
    known, waiting, dialogue_rank = set(), {}, {}
    saved, last_rank = Counter(), Counter()
    declined = set()
    fallback = ''
    for job,uid,source,kind,record,rank,tries,length,error in db.execute(
            'SELECT id,uid,source,kind,record,rank,tries,chars,error FROM jobs ORDER BY id'):
        last_rank[source] = max(last_rank[source],rank)
        if kind == 'dialogue':
            dialogue_rank[uid] = rank
            continue
        known.add(uid)
        if length is not None:
            saved[source,record] += 1
        if error == REFUSAL:
            declined.add((source,record))
        if tries == 0 and length is None:
            waiting[uid] = job
        else:
            fallback = source

    passes = defaultdict(lambda:defaultdict(list))
    with db:
        db.execute('BEGIN')
        db.execute('CREATE TABLE IF NOT EXISTS article_rotation '
                   '(seq INTEGER PRIMARY KEY, job INTEGER NOT NULL UNIQUE REFERENCES jobs(id))')
        db.execute('CREATE TABLE IF NOT EXISTS article_dispatch '
                   '(turn INTEGER PRIMARY KEY, job INTEGER NOT NULL UNIQUE REFERENCES jobs(id), available INTEGER)')
        # Import the previous client's dispatch order exactly once. Its history and all
        # job identities remain intact while the new weights replace the pending plan.
        if not db.execute('SELECT 1 FROM article_dispatch LIMIT 1').fetchone():
            db.execute('INSERT INTO article_dispatch(job) SELECT j.id FROM article_rotation r JOIN jobs j ON j.id=r.job '
                       'WHERE j.tries>0 OR j.chars IS NOT NULL ORDER BY r.seq')
        after = last_dispatched(db, fallback)
        db.execute('DELETE FROM article_rotation')
        for file in files:
            source = file.stem
            weight = weights.get(source,1)
            for row in eligible_records(file,templates,contexts,('article',)):
                record = str(row['record_id'])
                remaining = weight - saved[source,record]
                if remaining <= 0 or (source,record) in declined:
                    continue
                generation = 0
                prefix = job_prefix(row)
                while remaining:
                    generation += 1
                    row['generation_idx'] = generation
                    uid = identity(row,'article')
                    job = waiting.get(uid)
                    if job is None:
                        if uid in known:
                            continue
                        rank = dialogue_rank.get(identity(row,'dialogue'))
                        if rank is None:
                            last_rank[source] += 1
                            rank = last_rank[source]
                        job = add_job(db,row,run,uid,rank,prefix)
                        known.add(uid)
                    passes[source][generation].append(job)
                    remaining -= 1

        def visits(file):
            groups = passes[file.stem]
            yield from chain.from_iterable(groups[g] for g in sorted(groups))

        db.executemany('INSERT INTO article_rotation(seq,job) VALUES(?,?)',
                       enumerate(round_robin_sources(files,visits,after),1))
        slots = db.execute('SELECT count(*) FROM article_rotation').fetchone()[0]
        if slots < needed:
            raise ValueError(f'The current weights supply {slots:,} eligible article visits; {needed:,} new articles requested')
        db.executemany('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)', [
            (SIGNATURE_KEY,signature(weights)), ('article_rotation_after',after),
            ('article_rotation_start_turn',str(db.execute('SELECT coalesce(max(turn),0) FROM article_dispatch').fetchone()[0]))])
    print(f'Weighted article rotation after {after}: {slots:,} eligible article visits',flush=True)


class SourceQueue:
    """Rotate across source queues. A failed generation can free a later turn for its record."""
    def __init__(self, rows, sources, after, declined=()):
        self.sources = sorted(sources)
        self.bits = {s:1<<i for i,s in enumerate(self.sources)}
        self.order = deque(sorted(self.sources,key=lambda s:(s<=after,s)))
        self.groups = {s:deque() for s in self.sources}
        self.replay = deque()
        self.records = {}
        self.declined = set(declined)
        self.size = 0
        self.available = 0
        self.mask_at_pop = 0
        for job,source,record,turn in rows:
            if (source,record) in self.declined:
                continue
            self.records[job] = record
            if turn is None:
                self.append(job,source,record)
            else:
                self.replay.append((job,source))
                self.size += 1

    def append(self, job, source, record):
        self.records[job] = record
        self.groups[source].append(job)
        self.available |= self.bits[source]
        self.size += 1

    def appendleft(self, item):
        self.replay.appendleft(item)
        self.size += 1

    def popleft(self):
        self.size -= 1
        if self.replay:
            self.mask_at_pop = 0
            return self.replay.popleft()
        self.mask_at_pop = self.available
        for _ in range(len(self.order)):
            source = self.order[0]
            self.order.rotate(-1)
            jobs = self.groups[source]
            if jobs:
                job = jobs.popleft()
                if not jobs:
                    self.available &= ~self.bits[source]
                return job,source
        raise IndexError('Empty source rotation')

    def decline(self, source, record):
        self.declined.add((source,record))
        old = self.groups[source]
        self.groups[source] = deque(j for j in old if self.records[j]!=record)
        self.size -= len(old)-len(self.groups[source])
        pending = self.replay
        self.replay = deque((j,s) for j,s in pending if s!=source or self.records[j]!=record)
        self.size -= len(pending)-len(self.replay)
        if not self.groups[source]:
            self.available &= ~self.bits[source]

    def projected_counts(self, limit):
        """Count a prefix of the rotation without walking a million pending jobs."""
        counts = Counter()
        for _, source in self.replay:
            if limit == 0:
                break
            counts[source] += 1
            limit -= 1
        sizes = {s:len(self.groups[s]) for s in self.order if self.groups[s]}
        while limit and sizes:
            rounds = min(min(sizes.values()), limit // len(sizes))
            if not rounds:
                counts.update(list(sizes)[:limit])
                break
            for source in sizes:
                counts[source] += rounds
            limit -= rounds * len(sizes)
            sizes = {s:n-rounds for s,n in sizes.items() if n > rounds}
        return counts

    def __len__(self):
        return self.size

    def __iter__(self):
        yield from self.replay
        streams = [(s,iter(self.groups[s])) for s in self.order if self.groups[s]]
        while streams:
            remaining = []
            for source,stream in streams:
                job = next(stream,None)
                if job is not None:
                    yield job,source
                    remaining.append((source,stream))
            streams = remaining


def remaining_queue(db, run, saved):
    needed = max(0,run['target_pretrain_docs']-saved)
    stored = db.execute('SELECT value FROM meta WHERE key=?',(SIGNATURE_KEY,)).fetchone()
    if not stored or stored[0]!=signature(run['dialogue_source_weights']):
        if run.get('exhaust_article_rotation'):
            raise ValueError('The exhaust run requires the existing rotation and its original weights')
        build_rotation(db,run,needed)
    after = last_dispatched(db, db.execute("SELECT value FROM meta WHERE key='article_rotation_after'").fetchone()[0])
    sources = [p.stem for p in (ROOT/'raw_data').glob('*.jsonl')]
    declined = db.execute("SELECT DISTINCT source,record FROM jobs WHERE kind='article' AND error=?",(REFUSAL,)).fetchall()
    rows = db.execute("SELECT j.id,j.source,j.record,d.turn FROM article_rotation r JOIN jobs j ON j.id=r.job "
                      "LEFT JOIN article_dispatch d ON d.job=j.id WHERE j.tries=0 AND j.chars IS NULL AND j.current_batch IS NULL "
                      "ORDER BY (d.turn IS NULL),d.turn,r.seq")
    queue = SourceQueue(rows,sources,after,(tuple(row) for row in declined))
    if len(queue)<needed and not run.get('exhaust_article_rotation'):
        raise ValueError(f'The current weights supply {len(queue):,} remaining article visits; {needed:,} new articles requested')
    return queue


def later_visit(db, job_id, run):
    """One failed attempt releases one reservation. Allocate a fresh ID at the end of that source's passes."""
    source,record,data = db.execute('SELECT source,record,data FROM jobs WHERE id=?',(job_id,)).fetchone()
    row = json.loads(data)
    while True:
        row['generation_idx'] += 1
        uid = identity(row,'article')
        if not db.execute('SELECT 1 FROM jobs WHERE uid=?',(uid,)).fetchone():
            break
    partner = db.execute("SELECT rank FROM jobs WHERE uid=?",(identity(row,'dialogue'),)).fetchone()
    if partner:
        rank = partner[0]
    else:
        rank = 1 + max(db.execute('SELECT coalesce(max(rank),0) FROM jobs WHERE source=? AND kind=?',
                                  (source,kind)).fetchone()[0] for kind in ('article','dialogue'))
    new_job = add_job(db,row,run,uid,rank)
    db.execute('INSERT INTO article_rotation(job) VALUES(?)',(new_job,))
    return new_job,source,record
