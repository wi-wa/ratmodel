"""Prepare a durable, weighted article plan without holding the corpus in memory."""
from collections import Counter
from contextlib import closing
from itertools import islice
import json
import sqlite3

from generate_corpus import ROOT, record_visits, round_robin_sources

STORE = ROOT / 'outputs/local_articles'
DATABASE = STORE / 'articles.sqlite3'


def prepare(config):
    STORE.mkdir(parents=True, exist_ok=True)
    target = config['run']['target_pretrain_docs']
    weights = config['run']['dialogue_source_weights']
    paths = sorted((ROOT / 'raw_data').glob('*.jsonl'))
    contexts = json.loads((ROOT / 'prompts/story_contexts.json').read_text())
    templates = {name:(ROOT / 'prompts' / (name+'.txt')).read_text() for name in ('article','fiction_article')}
    spec = json.dumps(dict(target=target, weights=weights, templates=templates, contexts=contexts,
                           model=config['local_articles']['model']), sort_keys=True)
    if DATABASE.exists():
        with closing(sqlite3.connect(DATABASE)) as db:
            if db.execute("SELECT value FROM meta WHERE key='spec'").fetchone() != (spec,):
                raise ValueError('Saved article plan differs from the current configuration')
        return
    if type(target) is not int or target < 1 or any(type(w) is not int or w < 1 for w in weights.values()):
        raise ValueError('The target and source weights must be positive integers')
    if weights.keys() - {p.stem for p in paths}:
        raise ValueError('Unknown source in weights')
    staging = STORE / 'planning.sqlite3'
    staging.unlink(missing_ok=True)
    with closing(sqlite3.connect(staging)) as db:
        db.executescript("""
            CREATE TABLE inputs(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE jobs(seq INTEGER PRIMARY KEY, input_id INTEGER NOT NULL, source TEXT NOT NULL,
                rank INTEGER NOT NULL, generation INTEGER NOT NULL, chars INTEGER, tries INTEGER DEFAULT 0,
                retry_at REAL DEFAULT 0, error TEXT, UNIQUE(source,rank));
            CREATE INDEX pending ON jobs(retry_at,seq) WHERE chars IS NULL;
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        def visits(path):
            return record_visits(path, weights.get(path.stem, 1), templates, contexts, ('article',))

        ranks = Counter()
        input_ids = {}
        total = 0
        with closing(round_robin_sources(paths, visits)) as records:
            for total, rec in enumerate(islice(records, target), start=1):
                source = rec['source']
                key = (source, rec['record_id'])
                if key not in input_ids:
                    data = json.dumps(rec, ensure_ascii=False, separators=(',', ':'))
                    input_ids[key] = db.execute('INSERT INTO inputs(data) VALUES (?)',(data,)).lastrowid
                ranks[source] += 1
                db.execute('INSERT INTO jobs(seq,input_id,source,rank,generation) VALUES(?,?,?,?,?)',
                           (total,input_ids[key],source,ranks[source],rec['generation_idx']))
        if total < target:
            raise ValueError(f'Eligible records and weights provide only {total} of {target} articles')
        db.executemany('INSERT INTO meta VALUES(?,?)',[('spec',spec),('export_bytes','0')])
        db.commit()
    staging.replace(DATABASE)


if __name__=='__main__':
    import fcntl
    STORE.mkdir(parents=True,exist_ok=True)
    with (STORE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(json.loads((ROOT/'configs/config.json').read_text()))
