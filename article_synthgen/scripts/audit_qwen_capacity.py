"""Reconcile the saved corpus and reserved visits against the original eligible records, read-only."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import os
import random
import sqlite3

from article_rotation import REFUSAL, SIGNATURE_KEY, signature
from batch_plan import EXPORT, ROOT, STORE, path
from generate_corpus import eligible_records


def audit():
    run = json.loads((ROOT / 'configs/config.json').read_bytes())['run']
    weights = run['dialogue_source_weights']
    files = sorted((ROOT / 'raw_data').glob('*.jsonl'))
    if set(weights) != {p.stem for p in files}:
        raise ValueError('Source keys differ from the weights')
    saved, pending = Counter(), Counter()
    qwen_ranks = defaultdict(list)
    declined = set()
    with closing(sqlite3.connect(f'file:{STORE}/batch.sqlite3?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        meta = dict(db.execute('SELECT key,value FROM meta'))
        if meta[SIGNATURE_KEY] != signature(weights):
            raise ValueError('The persisted rotation uses different weights')
        for kind, file in EXPORT.items():
            if int(meta[kind]) != file.stat().st_size:
                raise ValueError(f'{kind} export differs from committed boundary')
        n_dialogues = db.execute("SELECT count(*) FROM jobs WHERE kind='dialogue' AND chars IS NOT NULL").fetchone()[0]
        for source, record, rank, chars, provider, error in db.execute(
                "SELECT source,record,rank,chars,provider,error FROM jobs WHERE kind='article' ORDER BY id"):
            key = (source, record)
            if chars is not None:
                saved[key] += 1
                if provider == 'local-vllm':
                    qwen_ranks[source].append(rank)
            if error == REFUSAL:
                declined.add(key)
            if error == 'Local Qwen request in flight':
                raise ValueError('Run the capacity audit at a clean checkpoint')
        for key in db.execute(
                'SELECT j.source,j.record FROM article_rotation r JOIN jobs j ON j.id=r.job '
                'WHERE j.tries=0 AND j.chars IS NULL AND j.current_batch IS NULL'):
            if key not in declined:
                pending[key] += 1
    templates = {f.stem: f.read_text() for f in (ROOT / 'prompts').glob('*article.txt')}
    contexts = json.loads((ROOT / 'prompts/story_contexts.json').read_bytes())
    calculated = Counter()
    totals, eligible = Counter(), Counter()
    for file in files:
        source = file.stem
        for row in eligible_records(file, templates, contexts, ('article',)):
            key = (source, str(row['record_id']))
            eligible[source] += 1
            if key not in declined:
                slots = max(0, weights[source] - saved[key])
                if slots:
                    calculated[key] = slots
                    totals[source] += slots
    if dict(pending) != dict(calculated):
        differences = [k for k in pending.keys() | calculated.keys() if pending[k] != calculated[k]]
        raise ValueError(f'Cap mismatches on {len(differences)} records, including {differences[:5]}')
    rng = random.Random(947620)
    extra_bytes = 0
    for source, slots in totals.items():
        # Use the same source mix as the remaining visits, counting export and allocated sample bytes.
        ranks = rng.sample(qwen_ranks[source], min(256, len(qwen_ranks[source])))
        sizes = [path(source, 'article', r).stat() for r in ranks]
        extra_bytes += slots * sum(s.st_size + s.st_blocks * 512 for s in sizes) / len(sizes)
    fs = os.statvfs(ROOT)
    n_saved, remaining = sum(saved.values()), sum(totals.values())
    return dict(saved_articles=n_saved, dialogues=n_dialogues, remaining=remaining, target=n_saved+remaining,
                eligible_inputs=sum(eligible.values()), eligible_sources=len(files), declined_records=len(declined),
                records_with_room=len(calculated), remaining_by_source={p.stem: totals[p.stem] for p in files},
                export_and_samples_bytes=round(extra_bytes), free_bytes=fs.f_bavail*fs.f_frsize,
                free_inodes=fs.f_favail, weights=weights)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2), flush=True)
