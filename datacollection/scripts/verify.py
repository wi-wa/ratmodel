"""Full census of offsets, legacy links, canonical trees and novel evidence."""

from net import *
from collections import Counter, defaultdict
import sqlite3


def run(out, require_vectors=True):
    path = out / "index.build"
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path, uri=True)
    db.executescript("""
 PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-256000; PRAGMA foreign_keys=ON;
 CREATE TABLE records(cid TEXT PRIMARY KEY,source TEXT,id TEXT,offset INTEGER,bytes INTEGER,articles INTEGER,dialogues INTEGER) WITHOUT ROWID;
 CREATE TABLE aliases(source TEXT,id TEXT,cid TEXT REFERENCES records,version INTEGER,offset INTEGER,bytes INTEGER,reason TEXT,PRIMARY KEY(source,id)) WITHOUT ROWID;
 """)
    db.execute("ATTACH DATABASE ? AS history", (f"file:{V}/history.sqlite?mode=ro",))
    db.executemany(
        "INSERT INTO records VALUES(?,?,?,?,?,?,?)",
        (
            (
                r["canonical_id"],
                r["source"],
                r["id"],
                r["offset"],
                r["bytes"],
                r["prior_articles"],
                r["prior_dialogues"],
            )
            for r in lines(out / "records.jsonl")
        ),
    )
    db.executemany(
        "INSERT INTO aliases VALUES(?,?,?,?,?,?,?)",
        (
            (r["source"], r["id"], r["canonical_id"], r["version"], r["offset"], r["bytes"], r["match"])
            for r in lines(out / "aliases.jsonl")
        ),
    )
    db.execute("CREATE INDEX by_cid ON aliases(cid)")
    db.execute(
        "CREATE TEMP TABLE exclude AS SELECT DISTINCT cid FROM aliases JOIN history.declined USING(source,id)"
    )
    declined = {k for (k,) in db.execute("select * from exclude")}
    assert db.execute("SELECT count(*) FROM aliases WHERE version=1").fetchone() == (53359,)
    assert db.execute(
        "SELECT count(*) FROM aliases JOIN history.originals USING(source,id,offset,bytes) WHERE version=1"
    ).fetchone() == (53359,)
    history = dict(
        db.execute(
            "SELECT kind,count(*) FROM history.samples JOIN aliases USING(source,id) JOIN records USING(cid) GROUP BY kind"
        )
    )
    assert history == {"pretrain": 1299800, "sft": 22738}, history
    assert db.execute("SELECT sum(articles),sum(dialogues) FROM records").fetchone() == (1299800, 22738)
    db.execute(
        'CREATE TEMP TABLE previous AS SELECT cid, sum(kind="pretrain") a,sum(kind="sft") d FROM history.samples JOIN aliases USING(source,id) GROUP BY cid'
    )
    assert not db.execute(
        "SELECT cid FROM records LEFT JOIN previous USING(cid) WHERE articles!=coalesce(a,0) OR dialogues!=coalesce(d,0) LIMIT 1"
    ).fetchone()
    print("all history links and counts matched", history, len(declined))
    for p in sorted((out / "inputs").glob("*.jsonl")):
        offset = 0
        loc = {
            i: (pos, n)
            for i, pos, n in db.execute(
                "SELECT id,offset,bytes FROM aliases WHERE source=? AND version=2", (p.stem,)
            )
        }
        for l in p.open("rb"):
            item = orjson.loads(l)
            assert loc.pop(item["id"]) == (offset, len(l))
            offset += len(l)
        assert not loc

    expected = read(out / "counts.json")
    counts = Counter()
    old = set()
    mapped = Counter()
    for (ids,) in db.execute(
        "select distinct comment_ids from history.samples where kind='pretrain' and comment_ids!='[]'"
    ):
        old.update(map(str, orjson.loads(ids)))
    chain_maps = defaultdict(set)
    legacy_seen = 0
    for cm in lines(out / "comment_map.jsonl"):
        mapped[cm["source"]] += len(cm["comments"])
        chain_maps[cm["canonical_id"]].update(cm["comments"].values())
        for k, v in cm["comments"].items():
            if k in old:
                old.add(v)
    for f in sorted((D / "raw_data").glob("*.jsonl")):
        n = sum(len({str(c["id"]) for c in r["comments"]}) for r in lines(f))
        assert mapped[f.stem] == n, (f.stem, n, mapped[f.stem])
        legacy_seen += n
    pending = defaultdict(list)
    ids = set()
    fresh_all = set()
    for job in lines(out / "candidates.jsonl"):
        key = job["candidate_id"]
        cid = job["canonical_id"]
        assert key not in ids and cid not in declined
        ids.add(key)
        for x in job["new_ids"]:
            assert x not in old and x not in fresh_all and x in job["comment_ids"], (cid, x)
            fresh_all.add(x)
        pending[cid].append(job)
        counts[job["kind"]] += 1
    print("candidate IDs and fresh comments", len(ids), len(fresh_all))
    canonical = set()
    for f in sorted((out / "sources").glob("*.jsonl")):
        pos = 0
        source = f.stem
        for l in f.open("rb"):
            r = orjson.loads(l)
            cid = r["id"]
            meta = r["metadata"]
            assert (
                cid not in canonical and source == r["source"] and dig(r["body"]) == meta["body_sha256"]
            )
            assert db.execute(
                "SELECT source,offset,bytes FROM records WHERE cid=?", (cid,)
            ).fetchone() == (source, pos, len(l))
            pos += len(l)
            canonical.add(cid)
            cm = {x["id"]: x for x in r["comments"]}
            assert len(cm) == len(r["comments"]) and chain_maps.pop(cid, set()) == cm.keys()
            for k in cm:
                visited = set()
                while k is not None:
                    assert k not in visited and k in cm
                    visited.add(k)
                    k = cm[k].get("parent_id")
            counts["comments"] += len(cm)
            for job in pending.pop(cid, []):
                lo, hi = job["body_span"]
                assert 0 <= lo <= hi <= len(r["body"])
                prev = None
                for x in job["comment_ids"]:
                    assert prev == cm[x]["parent_id"]
                    prev = x
                if job["kind"] == "document":
                    assert not meta["prior_articles"]
                if job["kind"] == "tail":
                    assert meta["prior_articles"] and lo > 0
    assert not chain_maps and not pending
    assert len(canonical) == sum(v.get("canonical", 0) for v in expected.values())
    assert counts["comments"] == sum(v.get("comments", 0) for v in expected.values())
    if require_vectors:
        assert set(read(out / "semantic_ids.json")) == canonical
    assert db.execute("pragma integrity_check").fetchone() == ("ok",)
    db.commit()
    db.close()
    path.replace(out / "index.sqlite")
    checks = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "READY.json":
            with p.open("rb") as h:
                checks[str(p.relative_to(out))] = hashlib.file_digest(h, "sha256").hexdigest()
    result = dict(
        history=history,
        originals=53359,
        original_comment_ids=legacy_seen,
        records=len(canonical),
        candidates=len(ids),
        new_comments=len(fresh_all),
        counts=counts,
        declined_groups=len(declined),
        embeddings=require_vectors,
        sha256=checks,
    )
    atom(out / ("READY.json" if require_vectors else "preview.json"), result)
    print({k: v for k, v in result.items() if k != "sha256"})


if __name__ == "__main__":
    run(V / sys.argv[1], "--preview" not in sys.argv)
