"""Quarantine previously counted Haiku outputs that fail the article validator."""
from collections import Counter
from contextlib import ExitStack, closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from batch_plan import EXPORT, OUT, ROOT, STORE, identity, path
from generate import extract
from generate_articles import IN_FLIGHT, validated_article
from local_article_plan import STORE as LOCAL

MODEL = 'claude-haiku-5-5'
ARCHIVE = ROOT / 'archives/quarantine/haiku-articles-2026-12-01'
MARKER = 'article_quarantine_in_progress'


def digest(file):
    with file.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stage(db, archive):
    original = EXPORT['article']
    boundary = int(db.execute("SELECT value FROM meta WHERE key='article'").fetchone()[0])
    if original.stat().st_size != boundary:
        raise RuntimeError('Article export and ledger offset differ before quarantine')
    entries = []
    before, retained, protected = (hashlib.sha256() for _ in range(3))
    counts = Counter()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp:
        bundle = Path(temp)/'bundle'
        bundle.mkdir()
        with original.open('rb') as source, (bundle/'retained.tmp').open('wb') as keep, (bundle/'pretrain.jsonl').open('wb') as quarantine:
            for line in source:
                doc = json.loads(line)
                before.update(line)
                reason = None
                if doc['model'] == MODEL:
                    if doc['kind'] != 'article' or extract('article', doc['model_output'])['text'] != doc['text']:
                        raise RuntimeError('Stored Haiku text differs from its provider response')
                    try:
                        validated_article(doc['model_output'])
                    except ValueError as exc:
                        reason = str(exc)
                else:
                    protected.update(line)
                    counts['other_models'] += 1
                if reason is None:
                    keep.write(line)
                    retained.update(line)
                    counts['retained'] += 1
                    continue
                src, rank = doc['source'], doc['rank']
                file = path(src, 'article', rank)
                sample = file.read_bytes()
                job = db.execute("SELECT id,uid,model,tries,chars FROM jobs WHERE source=? AND kind='article' AND rank=?",
                                 (src, rank)).fetchone()
                if (json.loads(sample) != doc or job is None or job['uid'] != identity(doc, 'article')
                    or job['model'] != MODEL or job['tries'] != 1 or job['chars'] != len(doc['text'])):
                    raise RuntimeError(f'Cannot verify original Haiku sample {src}/{rank}')
                entries.append(dict(job=job['id'], uid=job['uid'], source=src, rank=rank, chars=job['chars'],
                                    reason=reason, message_id=doc['provider_message_id'],
                                    sample_sha256=hashlib.sha256(sample).hexdigest(),
                                    export_line_sha256=hashlib.sha256(line).hexdigest()))
                quarantine.write(line)
            for handle in (keep, quarantine):
                handle.flush()
                os.fsync(handle.fileno())
        if not entries or len({e['uid'] for e in entries}) != len(entries):
            raise RuntimeError('Expected a nonempty set of distinct rejected samples')
        shutil.copymode(original, bundle/'retained.tmp')
        manifest = dict(model=MODEL, original_sha256=before.hexdigest(), original_bytes=boundary,
                        retained_sha256=retained.hexdigest(), retained_bytes=(bundle/'retained.tmp').stat().st_size,
                        protected_articles_sha256=protected.hexdigest(), protected_articles=counts['other_models'],
                        dialogue_sha256=digest(EXPORT['dialogue']), dialogue_summary_sha256=digest(OUT/'summary.json'),
                        retained_count=counts['retained'], entries=entries)
        with (bundle/'manifest.json').open('w') as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        sync_dir(bundle)
        bundle.rename(archive)
        sync_dir(archive.parent)


def install(db, archive):
    manifest = json.loads((archive/'manifest.json').read_bytes())
    rows = manifest['entries']
    with (archive/'pretrain.jsonl').open('rb') as handle:
        if [hashlib.sha256(line).hexdigest() for line in handle] != [e['export_line_sha256'] for e in rows]:
            raise RuntimeError('Quarantine export differs from the original rows')
    marker = db.execute('SELECT value FROM meta WHERE key=?', (MARKER,)).fetchone()
    if marker and marker[0] != str(archive):
        raise RuntimeError('A different quarantine is in progress')
    rejected = db.execute("SELECT count(*) FROM jobs WHERE model=? AND kind='article' AND chars IS NULL "
                          "AND error LIKE 'Quarantined: %'", (MODEL,)).fetchone()[0]
    if not marker and rejected:
        if all(db.execute("SELECT 1 FROM jobs WHERE id=? AND uid=? AND chars IS NULL AND error=?",
                          (e['job'], e['uid'], 'Quarantined: '+e['reason'])).fetchone() for e in rows):
            print('Already quarantined', len(rows), 'Haiku records')
            return
        raise RuntimeError('The quarantine and ledger disagree')
    original = EXPORT['article']
    staged = archive/'retained.tmp'
    if staged.exists():
        if digest(original) != manifest['original_sha256'] or digest(staged) != manifest['retained_sha256']:
            raise RuntimeError('One of the exports changed before replacement')
        with db:
            db.execute('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)', (MARKER, str(archive)))
        os.replace(staged, original)
        sync_dir(original.parent)
        sync_dir(archive)
    elif not marker or digest(original) != manifest['retained_sha256']:
        raise RuntimeError('Cannot verify the installed article export')
    for e in rows:
        live = path(e['source'], 'article', e['rank'])
        dest = archive/live.relative_to(OUT)
        if live.exists():
            if dest.exists() or digest(live) != e['sample_sha256']:
                raise RuntimeError(f'Quarantine sample collision at {dest}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            live.rename(dest)
            sync_dir(live.parent)
            sync_dir(dest.parent)
        if digest(dest) != e['sample_sha256']:
            raise RuntimeError(f'Archived sample checksum differs at {dest}')
    with db:
        for e in rows:
            result = db.execute("UPDATE jobs SET chars=NULL,error=? WHERE id=? AND uid=? AND model=? "
                                "AND kind='article' AND tries=1 AND current_batch IS NULL AND chars=?",
                                ('Quarantined: '+e['reason'], e['job'], e['uid'], MODEL, e['chars']))
            if result.rowcount != 1:
                raise RuntimeError(f"Unexpected ledger state for article {e['job']}")
        db.execute("UPDATE meta SET value=? WHERE key='article'", (str(manifest['retained_bytes']),))
        db.execute('DELETE FROM meta WHERE key=?', (MARKER,))
    print('Quarantined',len(rows),'Haiku records, retained',manifest['retained_count'],'articles')
    print(dict(Counter(e['reason'] for e in rows)), archive, sep='\n')


def main():
    with ExitStack() as stack:
        for lock in (STORE/'.lock', OUT/'.lock', LOCAL/'.lock'):
            fcntl.flock(stack.enter_context(lock.open('a')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = stack.enter_context(closing(sqlite3.connect(STORE/'batch.sqlite3')))
        db.row_factory = sqlite3.Row
        if (db.execute("SELECT 1 FROM batches WHERE state IN ('prepared','accepted','submitting') LIMIT 1").fetchone()
            or db.execute("SELECT 1 FROM jobs WHERE error=? LIMIT 1", (IN_FLIGHT,)).fetchone()):
            raise RuntimeError('Quarantine requires an idle corpus writer')
        if not ARCHIVE.exists():
            stage(db, ARCHIVE)
        install(db, ARCHIVE)


if __name__ == '__main__':
    main()
