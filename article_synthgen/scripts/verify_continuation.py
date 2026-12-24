"""Verify every released row against the public sources, receipts and original writer ledger."""
from collections import Counter
from contextlib import closing
import argparse
import hashlib
from itertools import groupby
import multiprocessing as mp

import orjson as j

import export_continuation as ex
from continuation_data import (MODEL, PROMPT_HASH, REVISION, TOKENIZER_HASH, identifier, readonly,
                               require, rows, sha, text_key)
from hf_read import BASE, OPTIONAL_GROUP, REVIEWED


def output_rows(root, manifest):
    paths = set()
    for i, f in enumerate(manifest["files"]):
        path = f"data/{OPTIONAL_GROUP}/{REVIEWED}-{i:05}.jsonl"
        require(path == f["path"], "Unexpected shard path")
        paths.add(root/path)
        data = (root/path).read_bytes()
        require(len(data) == f["bytes"] and sha(data) == f["sha256"] and data.endswith(b"\n"),
                f"Bad file {path}")
        lines = data.splitlines()
        require(len(lines) == f["rows"], f"Wrong row count for {path}")
        yield from map(j.loads, lines)
    require(paths == set((root / "data" / OPTIONAL_GROUP).glob("*.jsonl")), "Extra release shard")


def check_batch(batch):
    n, folder, pairs = batch
    stats = Counter()
    with closing(readonly(folder / "shards" / f"{n:04d}" / "ledger.sqlite")) as db:
        for source, row in pairs:
            uid = identifier(source["uid"])
            require(row["id"] == uid and row["run"] == REVIEWED, "Wrong identity")
            require(row["text"] == source["text"] and row["assignment"] == source["assignment"],
                    "Changed text or assignment")
            require(row["model"] == MODEL and row["model_revision"] == REVISION and
                    row["prompt_version"] == PROMPT_HASH and row["training_default"] is False
                    and row["model_reviewed"] is True and row["independent_review_pending"] is True,
                    "Missing review marker")
            require(row["source_id"] == row["sources"][0]["source_id"] and
                    [s["source_id"] for s in row["sources"]] ==
                    [i["canonical_id"] for i in source["inputs"]], "Parent mismatch")
            for src, inp in zip(row["sources"], source["inputs"], strict=True):
                require(all(src[key] == inp[key] for key in
                            ("kind", "candidate_id", "body_span", "comment_ids", "new_ids")),
                        "Evidence changed")
            require(not ex.flags(row), f"Unresolved screening issue {uid}")
            messages = ex.writer_messages(row, ex.RAW)
            original, = db.execute("SELECT request FROM attempts WHERE id=? AND stage='write'",
                                   (source["uid"],)).fetchone()
            require(messages == j.loads(original)["messages"]
                    and sha(j.dumps(messages)) == row["writer_sha256"], "Writer mismatch")
            count = len(ex.ENC.encode_ordinary(row["text"]))
            require(count == row["token_count"] == source["tokens"], "Tokenizer mismatch")
            stats.update(rows=1, tokens=count, two_parents=int(len(row["sources"]) == 2))
    return stats


def verify(args):
    manifest = j.loads((args.output / "manifest.json").read_bytes())
    require(manifest["base_revision"] == BASE and manifest["tokenizer_sha256"] == TOKENIZER_HASH,
            "Version mismatch")
    private = j.loads(args.decisions.read_bytes())
    peers, rejected = ex.load_peers(args.peer_report)
    require(set(rejected) <= private.keys(), "Peer flag lost")
    expected = Counter({k: v for k,v in manifest["dropped_by_first_reason"].items() if v})
    require(Counter(r[0] for r in private.values()) == expected, "Drop counts differ")
    require(Counter(v for rr in private.values() for v in rr) ==
            Counter(manifest["hits_including_overlaps"]), "Overlapping exclusions differ")
    ex.init_data(args)
    fingerprint = hashlib.sha256()
    out = output_rows(args.output, manifest)
    seen = set()
    decisions = set(private)

    def batches():
        for n, group in groupby(rows(args.run), key=lambda item: item[0]):
            batch = []
            for _, source in group:
                fingerprint.update(j.dumps(source))
                uid = identifier(source["uid"])
                if uid in private:
                    decisions.remove(uid)
                    continue
                row = next(out)
                key = text_key(row["text"])
                require(key not in seen, "Duplicate release text")
                seen.add(key)
                batch.append((source, row))
            yield n, args.run, batch
        require(next(out, None) is None and not decisions, "Unmatched rows or exclusions")

    stats = Counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for totals in pool.imap(check_batch, batches()):
            stats.update(totals)
    require(stats["rows"] + len(private) == manifest["input_rows"] == 75014 and
            stats["rows"] == manifest["rows"] and stats["tokens"] == manifest["tokens"] and
            stats["two_parents"] == manifest["two_parent_rows"] and
            manifest["contact_fields"] == ["text", "assignment"] and
            fingerprint.hexdigest() == manifest["input_sha256"] == peers["input_sha256"],
            "Release totals differ")
    print(j.dumps(dict(stats, excluded=len(private), files=len(manifest["files"]))).decode())


if __name__ == "__main__":
    verify(ex.arguments(argparse.ArgumentParser(description=__doc__)).parse_args())
