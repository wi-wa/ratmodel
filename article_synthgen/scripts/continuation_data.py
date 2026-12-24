"""Frozen evidence-continuation format, parent joins and checks shared by release tools."""
import base64
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

import numpy as np
import orjson as j
import tiktoken

from hf_read import REVIEWED

PROMPT_HASH = "7fbd90886fa195c16cc08bed449198ed15d2fe86449484b6eae65711c2bf6d01"
TOKENIZER_HASH = "1077325f6221991895e703418dbc0787a7fb5488a6623807830e588ee4aa10cc"
EXCLUSION_HASH = "815805a39e2d6f680dff60cef6a2f13f5a6e4647498d51dadc1f3ecd2a6fc5a8"
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
CHECKS = ("fidelity", "relevance", "novelty", "privacy")
RECEIPTS = Path(__file__).resolve().parents[1] / "generation_records/continuation"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def rows(folder):
    """Hash and reconcile each finished shard. The pilot and 0061 cannot enter."""
    seen = set()
    for n in range(61):
        sub = folder / "shards" / f"{n:04d}"
        receipt = (sub / "complete.json").read_bytes()
        frozen = RECEIPTS / sub.name / "complete.json"
        if frozen.exists():
            require(receipt == frozen.read_bytes(), f"Changed receipt {n}")
        info = j.loads(receipt)
        payload = (sub / "provisional.jsonl").read_bytes()
        require(info["sha256"] == sha(payload), f"Changed provisional file {n}")
        totals = Counter()
        for line in payload.splitlines():
            r = j.loads(line)
            require(r["uid"] not in seen and r["independent_review_pending"] is True
                    and all(r["review"].get(k) is True for k in CHECKS)
                    and r["prompt_hash"] == PROMPT_HASH == info["prompt_hash"]
                    and r["model"] == MODEL and r["model_revision"] == REVISION,
                    f"Invalid or repeated pass {n}")
            seen.add(r["uid"])
            totals.update(provisional=1, provisional_tokens=r["tokens"])
            yield n, r
        require(all(totals[k] == info["counts"][k] for k in totals), f"Wrong totals {n}")
    require(len(seen) == 75014, "Incomplete release input")


def encoder(path):
    data = path.read_bytes()
    require(sha(data) == TOKENIZER_HASH, "Wrong Mix v3 tokenizer")
    s = j.loads(data)
    return tiktoken.Encoding(name="mixv3", pat_str=s["pattern"],
        mergeable_ranks={base64.b64decode(v): i for i, v in enumerate(s["tokens"])},
        special_tokens={**s["special"], "<|endoftext|>": s["eos"]}, explicit_n_vocab=32768)


def validation_texts(folder, name, enc):
    tok = np.fromfile(folder / f"val_{name}_tokens.bin", dtype="<u2")
    off = np.load(folder / f"val_{name}_offsets.npy", allow_pickle=False)
    require(off[0] == 0 and off[-1] == len(tok) and np.all(np.diff(off) > 0), "Broken offsets")
    for lo, hi in zip(off, off[1:]):
        part = tok[lo:hi]
        yield enc.decode(part[part < 32759].tolist())


def text_key(text):
    return sha(text.strip().encode())


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return set(zip(w, w[1:], w[2:], w[3:], w[4:]))


def over55(a, b):
    return len(a & b) * 100 > 55 * len(a)


def identifier(uid):
    return sha((REVIEWED + "/" + uid).encode())


def public_source(meta, doc):
    require(meta["canonical_id"] == doc["id"] and meta["source"] == doc["source"], "Wrong join")
    return dict(source_id=doc["id"], source=doc["source"], record_id=doc["record_id"],
                source_url=doc["url"], url_kind=doc["url_kind"], candidate_id=meta["candidate_id"],
                kind=meta["kind"], body_span=meta["body_span"], comment_ids=meta["comment_ids"],
                new_ids=meta["new_ids"])


def evidence(src, doc):
    require((src["source_id"], src["source"], src["record_id"], src["source_url"], src["url_kind"])
            == (doc["id"], doc["source"], doc["record_id"], doc["url"], doc["url_kind"]),
            "Broken public source link")
    lo, hi = src["body_span"]
    require(0 <= lo <= hi <= len(doc["body"]), "Invalid body span")
    cm = {c["id"]: c["body"] for c in doc["comments"]}
    fresh = set(src["new_ids"])
    require(fresh <= set(src["comment_ids"]) <= cm.keys(), "Unmatched comments")
    return dict(title=doc["title"], body=doc["body"][lo:hi],
                comments=[dict(fresh=i in fresh, body=cm[i]) for i in src["comment_ids"]])


def readonly(path):
    wal = Path(str(path) + "-wal")
    require(not wal.exists() or not wal.stat().st_size, "Use a closed, checkpointed ledger")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
