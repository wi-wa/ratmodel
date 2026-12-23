"""Check the two frozen exports byte by byte against V1 input fields. Never edit them."""

from net import *
import multiprocessing as mp, sqlite3
from collections import Counter


def part(args):
    kind, k, n = args
    path = S / "outputs/corpus" / (kind + ".jsonl")
    start = path.stat().st_size * k // n
    stop = path.stat().st_size * (k + 1) // n
    out = C / f"links-{kind}-{k}.jsonl"
    with path.open("rb", buffering=2097152) as f, out.open("wb") as o:
        if start:
            f.seek(start - 1)
            f.readline()
        pos = f.tell()
        while pos < stop:
            line = f.readline()
            r = orjson.loads(line)
            key = r["source"], r["record_id"]
            title, body, cm = raw[key]
            inp = orjson.loads(r["user_input"])
            lo, hi = r["body_span"]
            ids = r["comment_ids"]
            assert (
                0 <= lo <= hi <= len(body)
                and inp["title"] == title
                and body[lo:hi] == inp["body"]
                and [cm[i] for i in ids] == inp.get("comments", [])
            ), (key, pos)
            put(
                o,
                [
                    kind,
                    *key,
                    r["rank"],
                    r["generation_idx"],
                    lo,
                    hi,
                    orjson.dumps(ids).decode(),
                    r["model"],
                    pos,
                    len(line),
                    dig(line),
                    dig(r["user_input"]),
                ],
            )
            pos += len(line)
    return out


def build():
    global raw
    raw = {}
    loc = []
    for p in sorted((D / "raw_data").glob("*.jsonl")):
        offset = 0
        for line in p.open("rb"):
            r = orjson.loads(line)
            key = p.stem, r["id"]
            assert key not in raw
            raw[key] = r["title"], r["body"], {c["id"]: c["body"] for c in r["comments"]}
            loc.append((*key, offset, len(line), dig(line)))
            offset += len(line)
    assert len(raw) == 53359
    print("loaded", len(raw))
    with mp.get_context("fork").Pool(6) as pool:
        parts = pool.map(part, [("sft", 0, 1)] + [("pretrain", i, 5) for i in range(5)])
    print("validated")
    path = V / "history.build"
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
 PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-450000; PRAGMA foreign_keys=ON;
 CREATE TABLE originals(source TEXT,id TEXT,offset INTEGER,bytes INTEGER,sha256 TEXT,PRIMARY KEY(source,id)) WITHOUT ROWID;
 CREATE TABLE samples(kind TEXT,source TEXT,id TEXT,rank INTEGER,generation_idx INTEGER,lo INTEGER,hi INTEGER,comment_ids TEXT,model TEXT,offset INTEGER,bytes INTEGER,sha256 TEXT,input_sha256 TEXT,
 PRIMARY KEY(kind,source,rank),FOREIGN KEY(source,id) REFERENCES originals) WITHOUT ROWID;
 CREATE TABLE declined(source TEXT,id TEXT,PRIMARY KEY(source,id)) WITHOUT ROWID;
 """)
    db.executemany("INSERT INTO originals VALUES(?,?,?,?,?)", loc)
    for p in parts:
        db.executemany("INSERT INTO samples VALUES(" + ",".join("?" * 13) + ")", lines(p))
    db.execute("CREATE INDEX by_input ON samples(source,id,kind)")
    ledger = sqlite3.connect(
        "file:" + str(S / "outputs/openrouter_batches/batch.sqlite3") + "?mode=ro&immutable=1", uri=True
    )
    db.executemany(
        "INSERT OR IGNORE INTO declined SELECT ?,?",
        ledger.execute(
            "SELECT source,record FROM jobs WHERE kind='article' AND error='Stop reason refusal'"
        ),
    )
    print("declined", db.execute("select count(*) from declined").fetchone())
    counts = dict(db.execute("SELECT kind,count(*) FROM samples GROUP BY kind"))
    assert (
        counts == {"pretrain": 1299800, "sft": 22738}
        and not db.execute("pragma foreign_key_check").fetchone()
    )
    db.commit()
    db.close()
    path.replace(V / "history.sqlite")
    for p in parts:
        p.unlink()
    print(counts)


if __name__ == "__main__":
    build()
