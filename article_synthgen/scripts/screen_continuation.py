"""Compare the provisional set with every published article and with itself.

Run before export. Only row IDs, run checksums and decisions are written to the
private report. Each child reads one checksummed public shard at a time.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import multiprocessing
from pathlib import Path

import numpy as np
import orjson as j

from continuation_data import encoder, identifier, over55, require, rows, sha, shingles, text_key, validation_texts
from hf_read import BASE, Dataset

# Materialized before forking so workers share the immutable text and parent indexes.
texts = []
uids = []
parents = defaultdict(list)
exact = defaultdict(list)
held_articles = set()
dataset = None


@lru_cache(maxsize=384)
def candidate(i):
    return shingles(texts[i].decode())


def check_shard(name):
    failed = defaultdict(set)
    stats = Counter()
    held = set()
    for line in io.BytesIO(dataset.read(name)):
        r = j.loads(line)
        key = text_key(r["text"])
        cid = r["source_id"]
        stats[r["run"]] += 1
        if key in held_articles:
            held.add(cid)
            stats["validation_matches"] += 1
        for i in exact.get(key, ()):
            failed["exact_published"].add(i)
        same = parents.get(cid)
        if same:
            ref = shingles(r["text"])
            for i in same:
                if over55(candidate(i), ref):
                    failed["published_containment"].add(i)
            stats["same_parent_comparisons"] += len(same)
    return stats, failed, held


def signatures(i):
    # Hash only to locate possible intersections. Count each distinct gram
    # before hashing so collisions can only enlarge this upper bound.
    grams = shingles(texts[i].decode())
    require(grams, "Empty gram set")
    return np.fromiter(map(hash, grams), dtype=np.int64, count=len(grams))


def all_peers(parts):
    """Exact directed test across the full pool, including different parents."""
    ends = np.cumsum([len(a) for a in parts])
    keys = np.concatenate(parts)
    order = keys.argsort()
    sorted_keys = keys[order]
    repeated = np.zeros(len(keys), dtype=bool)
    adjacent = sorted_keys[:-1] == sorted_keys[1:]
    repeated[order[:-1][adjacent]] = True
    repeated[order[1:][adjacent]] = True
    # A gram occurring only once globally cannot contribute to any match.
    # Every pair still capable of exceeding the threshold is checked as text.
    for i, end in enumerate(ends):
        begin = ends[i-1] if i else 0
        mask = repeated[begin:end]
        if mask.sum() * 100 <= (end - begin) * 55:
            continue
        selected = keys[begin:end][mask]
        lo = sorted_keys.searchsorted(selected)
        hi = sorted_keys.searchsorted(selected, side="right")
        postings = np.concatenate([order[a:b] for a, b in zip(lo, hi)])
        docs, counts = np.unique(ends.searchsorted(postings, side="right"), return_counts=True)
        for other in docs[100 * counts > 55 * (end - begin)]:
            if i != other and over55(candidate(i), candidate(int(other))):
                yield i
                break


def main(args):
    global dataset
    dataset = Dataset(args.hf, BASE)
    enc = encoder(args.validation / "tokenizer.json")
    if (args.validation / "val_articles_tokens.bin").is_file():
        held_articles.update(text_key(t) for t in validation_texts(args.validation, "articles", enc))
    else:
        reference = Path(__file__).resolve().parents[1] / "generation_records/high_yield"
        held_articles.update(j.loads((reference / "validation_articles.json").read_bytes()))
    require(len(held_articles) == 561, "Incomplete article holdout")
    fingerprint = hashlib.sha256()
    for i, (_, r) in enumerate(rows(args.run)):
        texts.append(r["text"].encode())
        uids.append(identifier(r["uid"]))
        fingerprint.update(j.dumps(r))
        exact[text_key(r["text"])].append(i)
        for part in r["inputs"]:
            parents[part["canonical_id"]].append(i)
    failures = defaultdict(set)
    for ids in exact.values():
        if len(ids) > 1:
            failures["exact_candidate"].update(ids)
    stats = Counter()
    held = set()
    paths = dataset.paths("articles")
    print(f"Checking {len(texts)} passes and {len(paths)} published shards", flush=True)
    # fork also gives every signatures worker the same process hash seed.
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for n, (count, reasons, ids) in enumerate(pool.imap_unordered(check_shard, paths), 1):
            stats.update(count)
            held.update(ids)
            for why, hits in reasons.items():
                failures[why].update(hits)
            if n % 10 == 0:
                print("Checked published shards", n, dict(stats), flush=True)
        require(stats["original"] == 1299800 and stats["high-yield"] == 2892697,
                "Base release count mismatch")
        for cid in held:
            failures["held_article_parent"].update(parents.get(cid, ()))
        print("Comparing all candidate pairs", flush=True)
        parts = pool.map(signatures, range(len(texts)), chunksize=80)
    failures["candidate_containment"].update(all_peers(parts))
    report = dict(base=BASE, input_sha256=fingerprint.hexdigest(), counts=dict(stats),
                  held_parents=sorted(held), validation_articles=len(held_articles),
                  excluded={reason: sorted(uids[i] for i in hits) for reason, hits in failures.items()})
    print(dict(stats), len(held_articles), len(held), {k:len(v) for k,v in failures.items()})
    with args.report.open("xb") as f:
        f.write(j.dumps(report, option=j.OPT_INDENT_2 | j.OPT_APPEND_NEWLINE))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args())
