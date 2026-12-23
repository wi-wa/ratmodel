from net import *
from collections import defaultdict, Counter
from urllib.parse import urlencode
from bs4 import BeautifulSoup


def cited():
    refs = defaultdict(set)
    papers = set()
    pattern = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5})", re.I)
    for f in sorted((D / "raw_data").glob("*.jsonl")):
        for r in lines(f):
            m = r["metadata"]
            s = f.stem
            for u in [r["id"], m.get("url"), m.get("arxiv_id")]:
                papers.update(pattern.findall(str(u)))
                papers.update(re.findall(r"^(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$", str(u)))
            if s in ("lesswrong", "alignment_forum"):
                for pid in set(
                    pattern.findall(r["body"] + " " + " ".join(c["body"] for c in r["comments"]))
                ):
                    refs[pid].add((s, r["id"]))
    atom(C / "existing_papers.json", sorted(papers))
    order = sorted(
        refs.keys() - papers,
        key=lambda k: (
            -len({p for s, p in refs[k]}),
            -sum(s == "alignment_forum" for s, p in refs[k]),
            k,
        ),
    )
    atom(C / "cited.json", {k: sorted(refs[k]) for k in order})
    print("Cited", len(order))


def openreview():
    terms = ["AI alignment", "AI safety", "mechanistic interpretability"]
    forums = {}
    for t in terms:
        offset = 0
        while True:
            u = "https://api2.openreview.net/notes/search?" + urlencode(
                dict(term='"' + t + '"', limit=100, offset=offset, content="title")
            )
            p = orjson.loads(get("or_index", u))
            for row in p["notes"]:
                if row["id"] == row["forum"]:
                    forums[row["forum"]] = row
            offset += len(p["notes"])
            if offset >= p["count"] or not p["notes"]:
                break
    atom(C / "openreview.json", forums)
    print("Forums", len(forums))
    with cf.ThreadPoolExecutor(2) as ex:
        list(
            ex.map(
                lambda x: batch(*x, 2),
                [
                    (
                        "or_discussions",
                        ["https://api2.openreview.net/notes?forum=" + i + "&limit=1000" for i in forums],
                    ),
                    (
                        "or_pdf",
                        [
                            "https://openreview.net/pdf?id=" + i
                            for i in forums
                            if "pdf" in i_get(forums[i])
                        ],
                    ),
                ],
            )
        )


def i_get(r):
    return r.get("content", {})


def index():
    quri = orjson.loads(
        get(
            "quri",
            "https://raw.githubusercontent.com/quantified-uncertainty/ai-safety-papers/master/data/database.json",
        )
    )
    refs = [dict(title=r.get("title"), url=r.get("url")) for r in quri]
    atlas = BeautifulSoup(get("atlas", "https://ai-safety-atlas.com/bibliography"), "lxml")
    refs.extend(
        dict(title=a.get_text(" ", strip=True), url=a["href"])
        for a in atlas.select('a[href^="https://"]')
    )
    atom(C / "bibliography.json", refs)
    print("Bibliography records", len(refs))


def papers():
    if not (C / "cited.json").exists():
        cited()
    ids = list(read(C / "cited.json"))
    known = set(read(C / "existing_papers.json"))
    for m in ("bibliography", "web_papers"):
        if (C / (m + ".json")).exists():
            for rec in read(C / (m + ".json")):
                for k in re.findall(
                    r"arxiv.org/(?:pdf|abs|html)/(\d{4}\.\d{4,5})", rec.get("url") or ""
                ):
                    if k not in known:
                        ids.append(k)
    ids = list(dict.fromkeys(ids))
    atom(C / "paper_ids.json", ids)
    batch("arxiv", ["https://arxiv.org/pdf/" + k for k in ids], 1)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
