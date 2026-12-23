"""Build the unabridged, untokenized raw-document and LessWrong thread pools."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def hash_held_out(key):
    # Match keyhash in claude_sft5/scripts/sft_prep_lw.py.
    return int.from_bytes(hashlib.sha1(key.encode()).digest()[:4], 'big') % 100 == 0


def held_out(source, record_id):
    return hash_held_out(f'lwraw/{source}/{record_id}')


def comment_tree(row, *, threads=False):
    comments = [
        c for c in row.get('comments') or []
        if (c.get('body') or '').strip() and not c.get('deleted')
        and not (threads and c.get('retracted'))
    ]
    ids = {c['id'] for c in comments}
    children = defaultdict(list)
    for c in comments:
        parent = c.get('parent_id')
        children[parent if parent in ids else None].append(c)
    return children


def raw_text(row):
    parts = [row.get('title') or '', row.get('body') or '']
    children = comment_tree(row)
    roots = children.get(None, [])
    if roots:
        parts.append('Comments')
    stack = [(c, False) for c in reversed(roots)]
    while stack:
        comment, reply = stack.pop()
        parts.append(('Reply:\n' if reply else 'Comment:\n') + comment['body'].strip())
        stack.extend((c, True) for c in reversed(children.get(comment['id'], [])))
    return '\n\n'.join(part.strip() for part in parts if part.strip())


def leaf_paths(root, children):
    """Yield each root-to-leaf path and character count in source order."""
    stack = [([root], len(root['body']))]
    while stack:
        chain, chars = stack.pop()
        replies = children.get(chain[-1]['id'])
        if replies:
            # Visit siblings in input order so exact ties go to the first branch.
            for reply in reversed(replies):
                stack.append((chain + [reply], chars + len(reply['body'])))
        else:
            yield chain, chars


def path_score(path):
    chain, chars = path
    return len(chain), chars


def longest_chain(root, children):
    chain, _ = max(leaf_paths(root, children), key=path_score)
    return chain


def threads_for_post(row, post_id, held):
    children = comment_tree(row, threads=True)
    for root in children.get(None, []):
        if not children.get(root['id']):
            continue
        chain = longest_chain(root, children)
        if any((c.get('karma') or 0) < 0 for c in chain):
            continue
        yield {
            'id': f"{post_id}/{root['id']}", 'post_id': post_id,
            'title': row['title'], 'post_body': row['body'],
            'chain': [{'text': c['body'].strip(), 'karma': c.get('karma') or 0} for c in chain],
            'held_out': held,
        }


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    stream.write('\n')


def file_stats(path, by_source):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        'count': sum(v['count'] for v in by_source.values()),
        'held_out': sum(v['held_out'] for v in by_source.values()),
        'by_source': by_source, 'bytes': path.stat().st_size, 'sha256': digest,
    }


def build(raw_dir, output, sources):
    files = sorted(raw_dir.glob('*.jsonl'))
    if {p.stem for p in files} != set(sources):
        raise ValueError('Raw source files do not match the configured sources')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_counts = {}
    thread_counts = {'lesswrong': {'count': 0, 'held_out': 0}}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.sft-mix1-') as tmp:
        stage = Path(tmp) / 'pools'
        stage.mkdir()
        with (stage / 'raw_docs.jsonl').open('w', encoding='utf-8') as docs, \
             (stage / 'threads.jsonl').open('w', encoding='utf-8') as threads:
            for path in files:
                source = path.stem
                counts = raw_counts[source] = {'count': 0, 'held_out': 0}
                seen = set()
                with path.open('rb') as records:
                    for line in records:
                        row = json.loads(line)
                        record_id = str(row['id'])
                        if record_id in seen or row['id'] is None:
                            raise ValueError(f'Non-unique or missing raw ID in {source}: {record_id}')
                        seen.add(record_id)
                        held = held_out(source, record_id)
                        write_row(docs, dict(id=record_id, source=source, text=raw_text(row), held_out=held))
                        counts['count'] += 1
                        counts['held_out'] += held
                        if source == 'lesswrong':
                            for thread in threads_for_post(row, record_id, held):
                                write_row(threads, thread)
                                thread_counts[source]['count'] += 1
                                thread_counts[source]['held_out'] += held
        manifest = {
            'held_out_rule': 'First 8 SHA-1 hex digits of UTF-8 lwraw/{source}/{id}, modulo 100 equals 0. Threads use the LessWrong post ID.',
            'thread_id': '{post_id}/{top_level_comment_id}',
            'files': {
                'raw_docs.jsonl': file_stats(stage / 'raw_docs.jsonl', raw_counts),
                'threads.jsonl': file_stats(stage / 'threads.jsonl', thread_counts),
            },
        }
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        stage.rename(output)
    return manifest


if __name__ == '__main__':
    config = json.loads((ROOT / 'configs/config.json').read_text())
    result = build(ROOT / 'raw_data', ROOT / 'outputs/sft_mix1', config['run']['dialogue_source_weights'])
    for name, entry in result['files'].items():
        print(f"{name}: {entry['count']} rows, {entry['held_out']} held out, {entry['bytes']} bytes")
