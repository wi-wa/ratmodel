"""Restore the frozen 36-visit generator from public Ratmodel files. Verify only by default."""
import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import io
import lzma
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import time

import orjson as j

from continuation_data import EXCLUSION_HASH, TOKENIZER_HASH
from generate_corpus import eligible_stream
from hf_read import BASE, DATASET, Dataset, RawIndex
from v2_36_inputs import (RUN, ROOT, SELECTION, SELECTION_SHA, EXPECTED, READY_SHA, MODEL, CAP,
                          WIDTH, TARGET, CONTEXTS, PROMPTS, check, digest)
from v2_inputs import RESTORED
from v2_prior import RUN as PILOT

REF = ROOT / "generation_records/high_yield"
PLAN = j.loads((REF / "manifest.json").read_bytes())
PRIOR_ROOT = "7417a3a75491efc41db44bf70872502941abdfc7502f99553d366f04e041361e"
sources = defaultdict(list)


def verified_file(root, revision, path, checksum):
    if root:
        data = (root / path).read_bytes()
    else:
        import requests
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{path}"
                response = requests.get(url, timeout=(15, 180))
                response.raise_for_status()
                data = response.content
                break
            except requests.RequestException:
                if attempt == 3:
                    raise RuntimeError(f"Cannot fetch {path}") from None
                time.sleep(2 ** attempt)
    check(sha256(data).hexdigest() == checksum, f"Changed file {path}")
    return data


def save_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    check(digest(path) == sha256(data).hexdigest(), f"Conflicting output {path}")


def selection(data):
    check(sha256(data).hexdigest() == SELECTION_SHA == PLAN["selection_sha"], "Changed selector")
    groups = defaultdict(dict)
    seen = set()
    for src, _, rows in map(j.loads, data.splitlines()):
        for cid, name, prior, screened, _, candidate, v1, nchars, ncomments in rows:
            if v1 or not screened:
                continue
            check(name == src and not prior and candidate and cid not in seen, "Invalid selection")
            groups[src][cid] = (nchars, ncomments)
            seen.add(cid)
    check(len(seen) == EXPECTED and groups.keys() == PLAN["sha256"].keys(), "Missing parents")
    return groups


def restore_source(job):
    name, wanted, write = job
    raw = io.BytesIO(b"".join(sources[name]))
    output = io.BytesIO()
    index = []
    for row in eligible_stream(raw, name, PROMPTS, CONTEXTS, ("article",)):
        cid = row["record_id"]
        if cid not in wanted:
            continue
        check(wanted.pop(cid) == (len(row["user_input"]), len(row["comment_ids"])), "Parent changed")
        row["system_prompt"] = row.pop("system_prompts")["article"]
        row["release"] = PLAN["release"]
        row["input_rank"] = row.pop("rank")
        row.pop("generation_idx")
        line = j.dumps(row) + b"\n"
        index.append((cid, output.tell(), len(line)))
        output.write(line)
    check(not wanted and sha256(output.getbuffer()).hexdigest() == PLAN["sha256"][name],
          f"Cannot reproduce input file {name}")
    if write:
        save_new(RUN / "inputs" / f"{name}.jsonl", output.getbuffer())
    return name, index, output.tell()


def check_prior(db):
    h = sha256()
    n = 0
    for (value,) in db.execute("SELECT digest FROM old ORDER BY digest"):
        h.update(value)
        n += 1
    check(n == 1299800 and h.hexdigest() == PRIOR_ROOT, "Changed V1 duplicate index")
    print("Verified original text digests", n, h.hexdigest(), flush=True)


def original_index(data, write):
    # Production only queries old.digest. Do not substitute this compact index for pilot FTS.
    path = RUN / "original.sqlite"
    if write and path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as previous:
            check_prior(previous)
        return
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE old(digest BLOB PRIMARY KEY) WITHOUT ROWID")
        names = [p for p in data.paths("articles") if Path(p).name.startswith("original-")]
        for name, shard in data.fetch(names):
            batch = []
            for line in io.BytesIO(shard):
                r = j.loads(line)
                check(r["run"] == "original", f"Unexpected run in {name}")
                batch.append((sha256(r["text"].strip().encode()).digest(),))
            db.executemany("INSERT INTO old VALUES(?)", batch)
        db.commit()
        check_prior(db)
        if write:
            with path.open("xb"):
                pass
            with closing(sqlite3.connect(path)) as disk:
                db.backup(disk)
                check_prior(disk)


def restore(args):
    check(args.workers >= 1, "Need a positive worker count")
    check(not args.write or not (RUN / "ledger.sqlite").exists(), "An active run exists")
    for key, value in dict(ready_sha=READY_SHA, cap=CAP, width=WIDTH, target=TARGET,
                           model=MODEL["model"], revision=MODEL["model_revision"], parents=EXPECTED,
                           slots=EXPECTED * CAP, sources=81, release="20261218-r2").items():
        check(PLAN[key] == value, f"Plan changed at {key}")
    inputs = {}
    for asset in j.loads((REF / "assets.json").read_bytes())["files"]:
        path = asset["path"]
        blob = verified_file(args.assets or args.hf, args.assets_revision, path, asset["sha256"])
        check(len(blob) == asset["bytes"], f"Size mismatch {path}")
        inputs[Path(path).name] = blob
    tokenizer = verified_file(args.hf, BASE, "models/v0/tokenizer.json", TOKENIZER_HASH)
    compressed = inputs["counts.jsonl.xz"]
    counts = lzma.decompress(compressed)
    groups = selection(counts)
    exclude = (REF / "excluded.json").read_bytes()
    check(sha256(exclude).hexdigest() == EXCLUSION_HASH, "Changed prior exclusions")
    references = j.loads(exclude)
    print("Verified selection, tokenizer, validation and exclusions", flush=True)
    if args.write:
        save_new(SELECTION, counts)
        save_new(PILOT / "excluded.json", exclude)
        save_new(RESTORED / "tokenizer.json", tokenizer)
        save_new(RESTORED / "heldout-13grams.sha256.bin", inputs["heldout-13grams.sha256.bin"])
    data = Dataset(args.hf, BASE, args.workers)
    raw = RawIndex(data)
    check(len(raw.records) == 238075 and len(raw.held) == 2885, "Changed raw corpus")
    for src, wanted in groups.items():
        check(raw.held.isdisjoint(wanted) and set(wanted).isdisjoint(references), f"Excluded input {src}")
    sources.clear()
    for line in raw.records.values():
        sources[j.loads(line)["source"]].append(line)
    # JSON insertion order is the original scheduler order. Preserve it for index.json.
    jobs = [(name, groups[name], args.write) for name in PLAN["sha256"]]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rebuilt = pool.map(restore_source, jobs, chunksize=1)
    sources.clear()
    del raw
    index = j.dumps({name: entries for name, entries, _ in rebuilt})
    check(sha256(index).hexdigest() == PLAN["index_sha"], "Index mismatch")
    print("Matched input files, parents, bytes, index", len(rebuilt), EXPECTED,
          sum(n for _, _, n in rebuilt), PLAN["index_sha"], flush=True)
    if args.write:
        save_new(RUN / "index.json", index)
    original_index(data, args.write)
    if args.write:
        save_new(RUN / "manifest.json", (REF / "manifest.json").read_bytes())
        from v2_36_ledger import manifest
        manifest(RUN)
    print("Restored" if args.write else "Verified without writing", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, help="Dataset root with data/, models/ and optionally generation/")
    p.add_argument("--assets", type=Path, help="Separate local root with generation/ assets")
    p.add_argument("--assets-revision", default="main", help="HF revision for the two SHA-pinned assets")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--write", action="store_true", help="Populate outputs/ in a fresh clone")
    restore(p.parse_args())
