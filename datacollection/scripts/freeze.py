"""Create the initial snapshot once. Subsequent checks compare rather than replace."""

import hashlib, json, sys, concurrent.futures as cf
from pathlib import Path
import orjson

D = Path(__file__).resolve().parents[1]


def check(item):
    k, p = item
    h = hashlib.sha256()
    n = 0
    fields = set()
    comments = 0
    cf = set()
    with p.open("rb", buffering=2097152) as f:
        if k.startswith("raw_data"):
            for l in f:
                h.update(l)
                n += 1
                d = orjson.loads(l)
                fields.update(d)
                comments += len(d["comments"])
                for c in d["comments"]:
                    cf.update(c)
        else:
            for block in iter(lambda: f.read(8388608), b""):
                h.update(block)
                if k.endswith(".jsonl"):
                    n += block.count(b"\n")
    return k, dict(
        bytes=p.stat().st_size,
        sha256=h.hexdigest(),
        records=n,
        fields=sorted(fields),
        comments=comments,
        comment_fields=sorted(cf),
    )


def freeze():
    sa = D.parent / "synthetic_articles"
    raw = D / "raw_data" if (D / "raw_data").exists() else sa / "raw_data"
    src = [("raw_data/" + p.name, p) for p in sorted(raw.glob("*.jsonl"))] + [
        (f, sa / f)
        for f in [
            "outputs/corpus/pretrain.jsonl",
            "outputs/corpus/sft.jsonl",
            "outputs/openrouter_batches/batch.sqlite3",
            "configs/config.json",
        ]
    ]
    with cf.ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(check, src))
    assert len(data) == 35
    assert sum(v["records"] for k, v in data.items() if k.startswith("raw_data")) == 53359
    assert sum(v["comments"] for v in data.values()) == 864595
    assert (
        data["outputs/corpus/pretrain.jsonl"]["sha256"]
        == "0db39dfd569d43898480226761f2d629f24e0860061c1c9292d1e74a9244ef61"
    )
    assert [data["outputs/corpus/" + s + ".jsonl"]["records"] for s in ("pretrain", "sft")] == [
        1299800,
        22738,
    ]
    file = D / "manifests/v1.json"
    if file.exists():
        old = json.loads(file.read_bytes())
        assert data == old, [k for k in data if data[k] != old.get(k)]
    else:
        assert "--init" in sys.argv
        with file.open("x") as f:
            json.dump(data, f, indent=2)
    print("V1 verified", len(data))


if __name__ == "__main__":
    freeze()
