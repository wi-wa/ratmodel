"""Verify both prompt messages for every original article, high-yield article and dialogue.

python scripts/verify_hf_prompts.py                      # pinned public release, in memory
python scripts/verify_hf_prompts.py --hf /path/to/dataset
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from generate_corpus import category, digest
from hf_read import BASE, Dataset, RawIndex

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    "original": (1299800, "7805e825d17e84fc666de50123bffff38718a279de30d70c031f5b0a043c6de7"),
    "high-yield": (2892697, "15c0b34d96d9ff7f8208c11a8f1d09f87f0a3bcff07c9e76b0ca7afc9e8db527"),
    "dialogues": (22738, "7bca0cec225b9c24b8572d1ced9f111c078b18730723b578928928a2c894bc1d"),
}
TEMPLATES = {f.stem: f.read_text(encoding="utf8") for f in (ROOT / "prompts").glob("*.txt")}
CONTEXT = json.loads((ROOT / "prompts/story_contexts.json").read_bytes())


def reconstruct(raw, row, kind):
    cid = row["source_id"]
    source, oid = row["source"], row["record_id"]
    if row["run"] == "original":
        doc = raw.original(cid, source, oid)
    elif row["run"] == "high-yield":
        doc = raw.record(cid)
        if (doc["source"], doc["id"]) != (source, oid):
            raise ValueError(f"Wrong canonical record for {cid}")
    else:
        raise ValueError(f"Unsupported prompt family {row['run']}")
    body = doc["body"]
    lo, hi = row["body_span"]
    if not 0 <= lo <= hi <= len(body):
        raise ValueError(f"Invalid span for {cid}")
    text = {"title": doc["title"], "body": body[lo:hi]}
    if hi < len(body):
        text["excerpt"] = True
    if row["comment_ids"]:
        by_id = {comment["id"]: comment["body"] for comment in doc["comments"]}
        text["comments"] = [by_id[ident] for ident in row["comment_ids"]]
    family = category(source, doc)
    system = TEMPLATES[kind]
    if family != "nonfiction":
        ctx = CONTEXT[family]
        if isinstance(ctx, dict):
            ctx = ctx[kind]
        system = TEMPLATES["fiction_" + kind].replace("{context}", ctx)
    return system, json.dumps(text, ensure_ascii=False, indent=2)


def verify(dataset):
    raw = RawIndex(dataset)
    if len(raw.records) != 238075:
        raise ValueError("Wrong raw release or incomplete source download")
    print(f"Verified {len(raw.records)} raw records from {dataset.revision}", flush=True)
    hashes = {k: [] for k in REFERENCES}
    cache = {}
    for group, kind in (("dialogues", "dialogue"), ("articles", "article")):
        for row in dataset.rows(group):
            tag = group if group == "dialogues" else row["run"]
            if tag not in REFERENCES:
                raise ValueError(f"Unexpected run {tag}")
            key = (tag, row["source_id"], row["source"], row["record_id"],
                   tuple(row["body_span"]), tuple(row["comment_ids"]))
            uid = digest(row["source"], row["record_id"], row["comment_ids"],
                         kind, row["generation_idx"])
            if uid != row["id"]:
                raise ValueError(f"ID mismatch {uid}")
            if key not in cache:
                cache[key] = b"".join(sha256(x.encode()).digest()
                                     for x in reconstruct(raw, row, kind))
            hashes[tag].append(sha256(bytes.fromhex(uid) + cache[key]).digest())
            if len(hashes[tag]) % 250000 == 0:
                print(tag, len(hashes[tag]), flush=True)
    report = {}
    for tag, values in hashes.items():
        # Bind the ID to both messages, ignoring shard and row order.
        values.sort()
        root = sha256(b"".join(values)).hexdigest()
        if (len(values), root) != REFERENCES[tag]:
            raise ValueError(f"Prompt mismatch for {tag}: {len(values)} rows, {root}")
        report[tag] = dict(count=len(values), sha256=root)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, help="Local dataset root containing data/")
    parser.add_argument("--revision", default=BASE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(verify(Dataset(args.hf, args.revision, args.workers)), indent=2))
