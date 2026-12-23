"""Link citation and discussion edges to canonical records. Missing references stay unresolved."""

from net import *
from collections import Counter


def write(out):
    native = {}
    by_alias = {}
    by_url = {}
    stats = Counter()
    for x in lines(out / "aliases.jsonl"):
        cid = x["canonical_id"]
        by_alias[x["source"], x["id"]] = cid
        if x["identity"]:
            native.setdefault(x["identity"], cid)
    for p in (out / "inputs").glob("*.jsonl"):
        for r in lines(p):
            u = r["metadata"].get("url")
            if u:
                by_url[u] = by_alias[p.stem, r["id"]]
    seen = set()
    with (out / "citations.jsonl").open("wb") as f:

        def edge(a, b, u):
            if not a or a == b or (a, b, u) in seen:
                return
            seen.add((a, b, u))
            stats["resolved" if b else "unresolved"] += 1
            put(f, dict(citing_id=a, cited_id=b, url=u))

        for pid, items in read(C / "cited.json").items():
            for s, k in items:
                edge(by_alias[s, k], native.get("arxiv:" + pid), "https://arxiv.org/abs/" + pid)
        for field in ("report_links", "report_arxiv"):
            for key, sources in read(C / (field + ".json")).items():
                for s, u, title in sources:
                    if field == "report_links":
                        edge(by_url.get(u), by_url.get(key), key)
                    else:
                        edge(by_url.get(u), native.get("arxiv:" + key), "https://arxiv.org/abs/" + key)
    print("citation links", stats)


if __name__ == "__main__":
    write(V / sys.argv[1])
