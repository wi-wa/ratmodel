"""Resolve one generated article or dialogue to its exact input and its V2 representative."""

from net import *
import sqlite3, argparse


def read_row(path, offset, size, checksum=None):
    with path.open("rb") as f:
        f.seek(offset)
        b = f.read(size)
    if checksum and dig(b) != checksum:
        raise ValueError(f"Changed bytes at {path.name} offset {offset}")
    return orjson.loads(b)


def lookup(source, rank, kind="pretrain", version="current"):
    out = V / version
    with sqlite3.connect(f"file:{V}/history.sqlite?mode=ro", uri=True) as db:
        db.execute("ATTACH DATABASE ? AS v2", (f"file:{out}/index.sqlite?mode=ro",))
        row = db.execute(
            """SELECT s.offset,s.bytes,s.sha256,o.offset,o.bytes,o.sha256,a.cid,r.source,r.offset,r.bytes
    FROM samples s JOIN originals o USING(source,id) JOIN v2.aliases a USING(source,id)
    JOIN v2.records r USING(cid) WHERE s.source=? AND s.rank=? AND s.kind=?""",
            (source, rank, kind),
        ).fetchone()
    if not row:
        raise KeyError((kind, source, rank))
    sample = read_row(S / "outputs/corpus" / (kind + ".jsonl"), *row[:3])
    original = read_row(D / "raw_data" / (source + ".jsonl"), *row[3:6])
    canonical = read_row(out / "sources" / (row[7] + ".jsonl"), *row[8:])
    assert canonical["id"] == row[6] and original["id"] == sample["record_id"]
    return {"sample": sample, "original": original, "canonical": canonical}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("rank", type=int)
    p.add_argument("--kind", choices=["pretrain", "sft"], default="pretrain")
    p.add_argument("--version", default="current")
    p.add_argument(
        "--show", choices=["sample", "original", "canonical", "input", "summary"], default="summary"
    )
    a = p.parse_args()
    r = lookup(a.source, a.rank, a.kind, a.version)
    if a.show == "input":
        print(r["sample"]["user_input"])
    elif a.show == "summary":
        print(
            a.kind, a.source, a.rank, r["original"]["id"], r["canonical"]["source"], r["canonical"]["id"]
        )
    else:
        print(orjson.dumps(r[a.show]).decode())
