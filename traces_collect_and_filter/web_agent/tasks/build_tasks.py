#!/usr/bin/env python3
"""Merge the Haiku-written task parts into the final task list.

  python3 build_tasks.py            -> tasks.jsonl ({"prompt"} only) + tasks_meta.jsonl (with category/difficulty)

Drops invalid lines, exact duplicates and near-duplicates (word-trigram Jaccard >= 0.5 or difflib ratio >= 0.85),
then picks 32 tasks per category (8 per difficulty where possible), 1,024 in total for 32 categories.
"""
import difflib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PER_CATEGORY, PER_DIFFICULTY = 32, 8
DIFFICULTIES = ('lookup', 'multi-hop', 'compare', 'deliverable')
random.seed(20261207)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def trigrams(text):
    w = words(text)
    return {tuple(w[i:i + 3]) for i in range(max(0, len(w) - 2))}


def near_duplicate(a, b):
    ta, tb = a['tri'], b['tri']
    overlap = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
    if overlap >= 0.5:
        return True
    return overlap >= 0.15 and difflib.SequenceMatcher(None, a['norm'], b['norm']).ratio() >= 0.85


rows, bad = [], 0
for path in sorted((HERE / 'parts').glob('part*.jsonl')):
    for line in path.read_text().splitlines():
        try:
            item = json.loads(line)
            prompt = ' '.join(str(item['prompt']).split())
            assert prompt and item['difficulty'] in DIFFICULTIES
            rows.append({'prompt': prompt, 'category': str(item['category']).strip(),
                         'difficulty': item['difficulty'], 'part': path.stem})
        except (ValueError, KeyError, AssertionError):
            bad += 1

kept, dropped = [], 0
for row in rows:
    row['norm'], row['tri'] = ' '.join(words(row['prompt'])), trigrams(row['prompt'])
    if any(near_duplicate(row, other) for other in kept):
        dropped += 1
        continue
    kept.append(row)

by_cat = defaultdict(lambda: defaultdict(list))
for row in kept:
    by_cat[(row['part'], row['category'])][row['difficulty']].append(row)

chosen = []
for key, groups in sorted(by_cat.items()):
    picked = []
    for difficulty in DIFFICULTIES:
        pool = groups.get(difficulty, [])
        random.shuffle(pool)
        picked += pool[:PER_DIFFICULTY]
    rest = [r for d in DIFFICULTIES for r in groups.get(d, []) if r not in picked]
    random.shuffle(rest)
    picked += rest[:max(0, PER_CATEGORY - len(picked))]   # top up a category short on one difficulty
    chosen += picked[:PER_CATEGORY]

random.shuffle(chosen)
with open(HERE / 'tasks.jsonl', 'w') as f:
    for row in chosen:
        f.write(json.dumps({'prompt': row['prompt']}, ensure_ascii=False) + '\n')
with open(HERE / 'tasks_meta.jsonl', 'w') as f:
    for i, row in enumerate(chosen):
        f.write(json.dumps({'id': f'task-{i:04d}', 'category': row['category'], 'difficulty': row['difficulty'],
                            'prompt': row['prompt']}, ensure_ascii=False) + '\n')

print(f'read {len(rows)} valid rows ({bad} invalid), dropped {dropped} near-duplicates, kept {len(kept)}')
print(f'categories: {len(by_cat)}; chosen {len(chosen)} tasks')
short = {k[1]: sum(len(v) for v in g.values()) for k, g in by_cat.items() if sum(len(v) for v in g.values()) < PER_CATEGORY}
if short:
    print('categories with fewer than', PER_CATEGORY, 'tasks after dedupe:', short)
