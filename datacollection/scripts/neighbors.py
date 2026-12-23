"""Optional topical neighbors are review hints. They never trigger a deletion."""

from net import *
import sqlite3


def build(out):
    import numpy as np
    from usearch.index import Index

    db = sqlite3.connect("file:" + str(C / "embeddings.sqlite") + "?mode=ro", uri=True)
    labels = []
    vecs = []
    for x in lines(out / "records.jsonl"):
        r = db.execute("SELECT v FROM vectors WHERE hash=?", (x["embedding_key"],)).fetchone()
        if r is None:
            raise ValueError("Run embed.py to index " + x["source"])
        labels.append(x["canonical_id"])
        vecs.append(np.frombuffer(r[0], dtype=np.float16))
    a = np.stack(vecs)
    del vecs
    index = Index(
        ndim=384, metric="cos", dtype="f16", connectivity=16, expansion_add=64, expansion_search=60
    )
    index.add(np.arange(len(a), dtype=np.uint64), a, threads=8)
    index.save(str(out / "semantic.usearch"))
    atom(out / "semantic_ids.json", labels)
    n = 0
    seen = set()
    with (out / "semantic_review.jsonl").open("wb") as f:
        for start in range(0, len(a), 2000):
            result = index.search(a[start : start + 2000], count=6, threads=8)
            for j, (keys, ds) in enumerate(zip(result.keys, result.distances)):
                for k, d in zip(keys, ds):
                    i = j + start
                    k = int(k)
                    if i == k or d > 0.10:
                        continue
                    pair = tuple(sorted([i, k]))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    n += 1
                    put(
                        f,
                        dict(
                            left=labels[i],
                            right=labels[k],
                            similarity=round(1 - float(d), 5),
                            action="review",
                        ),
                    )
    print("embeddings", len(a), "review pairs", n)


if __name__ == "__main__":
    build(V / sys.argv[1])
