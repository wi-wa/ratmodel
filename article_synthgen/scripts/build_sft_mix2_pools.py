"""Build complete extra LessWrong branches and export the original generated chats."""
from collections import Counter
import json
from pathlib import Path
import tempfile

from build_sft_mix1_pools import (
    ROOT, comment_tree, file_stats, hash_held_out, held_out, leaf_paths, path_score, write_row,
)


def extra_paths(row):
    tree = comment_tree(row, threads=True)
    # Keep the mix 1 parent links. A negative comment cannot be traversed or
    # promote its descendants to the top level.
    children = {parent: [c for c in replies if (c.get('karma') or 0) >= 0]
                for parent, replies in tree.items()}
    for root in children.get(None, ()):
        if not children.get(root['id']):
            continue
        ranked = sorted(leaf_paths(root, children), key=path_score, reverse=True)
        longest, _ = ranked[0]
        covered = {c['id'] for c in longest}
        for chain, _ in ranked[1:]:
            new_from = next((i for i, c in enumerate(chain) if c['id'] not in covered), len(chain))
            if len(chain) - new_from >= 2:
                covered.update(c['id'] for c in chain[new_from:])
                yield chain, new_from


def build_branches(source_path, output_path):
    counts = {'count': 0, 'held_out': 0}
    chars = {'new': 0, 'context': 0}
    with source_path.open('rb') as posts, output_path.open('w', encoding='utf-8') as out:
        for line in posts:
            post = json.loads(line)
            post_id = str(post['id'])
            held = held_out('lesswrong', post_id)
            for path, new_from in extra_paths(post):
                chain = [{'text': c['body'].strip(), 'karma': c.get('karma') or 0} for c in path]
                write_row(out, {
                    'id': f"{post_id}/{path[0]['id']}/{path[-1]['id']}", 'post_id': post_id,
                    'title': post['title'], 'post_body': post['body'], 'chain': chain,
                    'new_from': new_from, 'held_out': held,
                })
                counts['count'] += 1
                counts['held_out'] += held
                chars['context'] += sum(len(c['text']) for c in chain[:new_from])
                chars['new'] += sum(len(c['text']) for c in chain[new_from:])
    stats = file_stats(output_path, {'lesswrong': counts})
    stats['comment_characters'] = chars
    return stats


def export_dialogues(source_path, output_path):
    seen = set()
    counts, held_counts = Counter(), Counter()
    with source_path.open('rb') as dialogues, output_path.open('w', encoding='utf-8') as out:
        for line in dialogues:
            row = json.loads(line)
            source = row['source']
            dialogue_id = f"lwdial/{source}/{row['rank']}/{row['generation_idx']}"
            if dialogue_id in seen:
                raise ValueError(f'Duplicate dialogue ID {dialogue_id}')
            seen.add(dialogue_id)
            held = hash_held_out(dialogue_id)
            write_row(out, dict(id=dialogue_id, source=source, messages=row['messages'], held_out=held))
            counts[source] += 1
            held_counts[source] += held
    return file_stats(output_path, {
        source: {'count': n, 'held_out': held_counts[source]} for source, n in sorted(counts.items())
    })


def build(root):
    destination = root / 'outputs/sft_mix2'
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.sft-mix2-') as tmp:
        stage = Path(tmp) / 'pools'
        stage.mkdir()
        branches = build_branches(root / 'raw_data/lesswrong.jsonl', stage / 'thread_branches.jsonl')
        dialogues = export_dialogues(root / 'outputs/corpus/sft.jsonl', stage / 'dialogues.jsonl')
        manifest = {
            'files': {'thread_branches.jsonl': branches, 'dialogues.jsonl': dialogues},
            'branch_id': '{post_id}/{top_level_comment_id}/{leaf_comment_id}',
            'dialogue_id': 'lwdial/{source}/{rank}/{generation_idx}',
            'held_out_rule': 'First 8 hex digits of SHA-1 of the UTF-8 key, modulo 100 equals 0. Branch key is lwraw/lesswrong/{post_id}. Dialogue key is its id.',
            'new_from': 'Zero-based index of the first new comment. Character totals count stored comment text before and from this index, excluding the post title and body.',
            'branch_coverage': 'Reserve the longest valid path per top-level comment. Walk valid paths in descending order of comment count then body character count, retaining input order on ties. Keep a path when at least two comments are new.',
            'dialogue_validation': {'requested': 256, 'available_in_hash_split': dialogues['held_out'],
                                    'shortfall': max(0, 256 - dialogues['held_out'])},
        }
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        stage.rename(destination)
    return manifest


if __name__ == '__main__':
    manifest = build(ROOT)
    for name, stats in manifest['files'].items():
        print(f"{name}: {stats['count']} rows, {stats['held_out']} held out, sha256 {stats['sha256']}")
    print('Branch comment characters:', manifest['files']['thread_branches.jsonl']['comment_characters'])
