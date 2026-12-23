"""Select weighted records and checkpoint existing training data for OpenRouter batches."""
import json
import os
from collections import Counter
from contextlib import closing

from generate import ROOT, extract
from generate_corpus import OUT, KINDS, dialogue_turn_bounds, digest, record_visits, round_robin_sources, save

STORE = ROOT / 'outputs/openrouter_batches'
EXPORT = {'article': OUT / 'pretrain.jsonl', 'dialogue': OUT / 'sft.jsonl'}


def route(run, row, kind, cfg):
    if kind == 'article':
        return run['model'], cfg['article_provider'], run['effort_level']
    prefix = 'nonfiction_dialogue' if row['category'] == 'nonfiction' else 'fiction_dialogue'
    return tuple(run[prefix + '_' + k] for k in ('model', 'provider', 'effort_level'))


def identity(row, kind):
    return digest(row['source'], row['record_id'], row['comment_ids'], kind, row['generation_idx'])


def chars(parsed, kind):
    return len(parsed['text']) if kind == 'article' else sum(len(m['content']) for m in parsed['messages'])


def path(source, kind, rank):
    return OUT / 'samples' / source / kind / (str(rank) + '.json')


def extend_plan(db, config, counts, targets, after):
    run = config['run']
    weights = run['dialogue_source_weights']
    sources = sorted((ROOT/'raw_data').glob('*.jsonl'))
    if weights.keys() - {p.stem for p in sources} or any(type(v) != int or v < 1 for v in weights.values()):
        raise ValueError('Invalid source weights')
    contexts = json.loads((ROOT/'prompts/story_contexts.json').read_text())
    templates = {p.stem:p.read_text() for p in (ROOT/'prompts').glob('*.txt')}

    # Count every existing slot, including skipped failures and outstanding batches.
    # The cap is per raw record even if older jobs chose a different comment chain.
    used = Counter()
    last_rank = Counter()
    ranks_by_uid = {}
    for uid, source, record, kind, rank in db.execute('SELECT uid,source,record,kind,rank FROM jobs'):
        used[source,record,kind] += 1
        last_rank[source] = max(last_rank[source], rank)
        ranks_by_uid[uid] = rank

    def remaining_visits(path):
        source = path.stem
        weight = weights.get(source, 1)
        with closing(record_visits(path, weight, templates, contexts, KINDS)) as records:
            for row in records:
                record = str(row['record_id'])
                ids = {k:identity(row,k) for k in KINDS}
                needed = [k for k in KINDS if counts[k] < targets[k] and
                          used[source,record,k] < weight and ids[k] not in ranks_by_uid]
                if needed:
                    yield row, ids, needed

    with closing(round_robin_sources(sources, remaining_visits, after)) as visits:
        for row, ids, needed in visits:
            source = row['source']
            record = str(row['record_id'])
            # Pair a missing kind with its original partner when resuming an unequal target.
            rank = next((ranks_by_uid[uid] for uid in ids.values() if uid in ranks_by_uid), None)
            if rank is None:
                last_rank[source] += 1
                rank = last_rank[source]
            for kind in needed:
                if path(source,kind,rank).exists():
                    raise RuntimeError(f'Unindexed sample at {source}/{kind}/{rank}')
                r = dict(row,rank=rank)
                r['system_prompt'] = r.pop('system_prompts')[kind]
                model,provider,effort = route(run,r,kind,config['batch'])
                db.execute('INSERT INTO jobs(uid,kind,source,rank,record,model,provider,effort,data) VALUES(?,?,?,?,?,?,?,?,?)',
                           (ids[kind],kind,source,rank,record,model,provider,effort,json.dumps(r,ensure_ascii=False)))
                counts[kind] += 1
                used[source,record,kind] += 1
                ranks_by_uid[ids[kind]] = rank
            if all(counts[k] == targets[k] for k in KINDS):
                db.execute("INSERT OR REPLACE INTO meta VALUES('last_visit_source',?)",(source,))
                return
    raise ValueError(f'Eligible records exhausted at {dict(counts)} with targets {targets}')


def migrate_batch_accounts(db):
    if 'account' not in {c[1] for c in db.execute('PRAGMA table_info(batches)')}:
        with db:
            db.execute("ALTER TABLE batches ADD COLUMN account TEXT NOT NULL DEFAULT 'mwdf'")


def prepare(db, config):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS jobs(
            id INTEGER PRIMARY KEY, uid TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, source TEXT NOT NULL,
            rank INTEGER NOT NULL, record TEXT NOT NULL, model TEXT NOT NULL, provider TEXT, effort TEXT,
            data TEXT, chars INTEGER, pilot INTEGER DEFAULT 0, tries INTEGER DEFAULT 0,
            current_batch TEXT, error TEXT, UNIQUE(source,kind,rank));
        CREATE TABLE IF NOT EXISTS batches(token TEXT PRIMARY KEY, model TEXT NOT NULL, provider TEXT NOT NULL,
            created REAL NOT NULL, remote TEXT UNIQUE, state TEXT NOT NULL, error TEXT,
            account TEXT NOT NULL DEFAULT 'mwdf');
        CREATE TABLE IF NOT EXISTS members(token TEXT, job INTEGER, PRIMARY KEY(token, job));
        CREATE INDEX IF NOT EXISTS pending ON jobs(model,pilot,chars,current_batch);
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    """)
    migrate_batch_accounts(db)
    run, cfg = config['run'], config['batch']
    targets = dict(article=run['target_pretrain_docs'], dialogue=run['target_sft_docs'])
    def meta(k):
        r = db.execute('SELECT value FROM meta WHERE key=?',(k,)).fetchone()
        return r[0] if r else None
    for k, f in EXPORT.items():
        f.parent.mkdir(parents=True,exist_ok=True)
        if meta(k) is None:
            with db, f.open('a+b') as h:
                h.seek(0)
                for line in h:
                    r = json.loads(line)
                    saved = json.loads(path(r['source'],k,r['rank']).read_bytes())
                    if saved != r or r['kind'] != k:
                        raise RuntimeError(f'Export differs from sample for {r["source"]}/{k}/{r["rank"]}')
                    parsed = extract(k, r['model_output'], dialogue_turn_bounds(r))
                    if any(r[key] != val for key,val in parsed.items()):
                        raise ValueError('Saved training output differs from parsed response')
                    db.execute('INSERT INTO jobs(uid,kind,source,rank,record,model,chars) VALUES(?,?,?,?,?,?,?)',
                               (identity(r,k),k,r['source'],r['rank'],str(r['record_id']),r['model'],chars(parsed,k)))
                db.execute('INSERT INTO meta VALUES(?,?)',(k,str(h.tell())))
        else:
            boundary = int(meta(k))
            if f.stat().st_size < boundary:
                raise RuntimeError(f'Export shorter than committed checkpoint: {f}')
            if f.stat().st_size > boundary:
                with f.open('r+b') as h:
                    h.truncate(boundary)
                    os.fsync(h.fileno())
    counts = Counter(dict(db.execute('SELECT kind,count(*) FROM jobs GROUP BY kind')))
    if any(counts[k] > targets[k] for k in KINDS):
        raise ValueError('Configured target is below the saved plan')
    with db:
        if any(counts[k] < targets[k] for k in KINDS):
            extend_plan(db, config, counts, targets, meta('last_visit_source') or '')
        if not meta('pilot'):
            for model in {run['model'],run['fiction_dialogue_model']}:
                # Distinct source records. Alternate types on routes handling both.
                queues = [iter(db.execute('SELECT id,source,record FROM jobs WHERE model=? AND kind=? AND chars IS NULL ORDER BY id',(model,k)).fetchall()) for k in KINDS]
                seen = set()
                while queues and len(seen) < cfg['pilot_per_model']:
                    for queue in queues.copy():
                        for job,source,record in queue:
                            if (source,record) not in seen:
                                seen.add((source,record))
                                db.execute('UPDATE jobs SET pilot=1 WHERE id=?',(job,))
                                break
                        else:
                            queues.remove(queue)
                        if len(seen) == cfg['pilot_per_model']:
                            break
                if len(seen) != cfg['pilot_per_model']:
                    raise ValueError(f'Insufficient distinct pending records for {model} pilot')
            db.execute("INSERT INTO meta VALUES('pilot','selected')")
    print('Plan:',dict(counts),flush=True)


def snapshot(db, phase, max_attempts):
    for kind,filename in [('dialogue','summary.json'),('article','article_summary.json')]:
        groups = {}
        models = set()
        for source,rank,length,model in db.execute('SELECT source,rank,chars,model FROM jobs WHERE kind=?',(kind,)):
            group = groups.setdefault(source,dict(target=0,article={},dialogue={}))
            group['target'] += 1
            if length is not None:
                group[kind][rank] = length
            else:
                models.add(model)
        import time
        skipped = [rank for (rank,) in db.execute('SELECT id FROM jobs WHERE kind=? AND chars IS NULL '
                                                   'AND current_batch IS NULL AND tries >= ?', (kind,max_attempts))]
        done = all(len(g[kind]) == g['target'] for g in groups.values())
        state = 'Complete' if done else phase
        total = sum(g['target'] for g in groups.values())
        if skipped and sum(len(g[kind]) for g in groups.values()) + len(skipped) == total:
            state = 'Finished with skipped outputs'
        save(OUT/filename, dict(state=state,kinds=[kind],updated=int(time.time()),
             model=' / '.join(sorted(models)) or 'OpenRouter batch',sources=groups,failed=skipped))
