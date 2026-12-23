from common import *
import pyarrow.parquet as pq


def rows(n, cols=None):
    for p in sorted((C / "snapshots" / n).glob("*.parquet")):
        for part in pq.ParquetFile(p).iter_batches(1024, columns=cols, use_threads=False):
            yield from part.to_pylist()


def matched(title):
    return re.search(
        r"(?i)\b(?:ai safety|AI alignment|mechanistic interpretability|aligning (?:large )?language models|AI governance|existential risks?|reward hacking|scheming|deceptive alignment|scalable oversight|superalignment)\b",
        title or "",
    )


def reviews():
    selected = read(C / "openreview.json")
    papers = {}
    by_paper = defaultdict(dict)
    replies = {}
    aids = {}
    for x in rows("or_papers"):
        i = x["paper_openreview_id"]
        if i in selected or matched(x["title"]):
            papers[i] = x
    for x in rows("or_arxiv"):
        aids[x["paper_openreview_id"]] = x["arxiv_id"]
    for x in rows("or_papers-reviews", ["paper_openreview_id", "review_openreview_id"]):
        i = x["paper_openreview_id"]
        if i in papers:
            replies[x["review_openreview_id"]] = i
    for x in rows("or_reviews"):
        j = x["review_openreview_id"]
        if j not in replies:
            continue
        i = replies[j]
        ref = x["replyto_openreview_id"]
        try:
            data = orjson.loads(x["content"])
            b = "\n\n".join(k + "\n" + v for k, v in data.items() if isinstance(v, str) and v.strip())
        except Exception:
            b = x["content"]
        if b and len(b.strip()) >= 40:
            by_paper[i][j] = dict(
                id=j, parent_id=None if ref == i else ref, body=b, author=x["writer"], postedAt=x["time"]
            )
    for x in rows(
        "nhop",
        [
            "openreview_submission_id",
            "arxiv_id",
            "title",
            "abstract",
            "reviews",
            "comments",
            "full_text",
        ],
    ):
        i = x["openreview_submission_id"]
        if not i or not (i in selected or matched(x["title"])):
            continue
        papers.setdefault(i, x)
        if x["arxiv_id"]:
            aids[i] = x["arxiv_id"]
        if not by_paper[i]:
            for c in x["reviews"] or []:
                b = c["review"]
                key = c["review_id"] or dig(str(b))
                if b and isinstance(b, str):
                    by_paper[i][key] = dict(id=key, parent_id=None, body=b)
            for c in x["comments"] or []:
                b = c["comment"]
                if b:
                    by_paper[i][dig(b)] = dict(id=dig(b), parent_id=None, body=b, unlinked=True)
    for i, x in selected.items():
        if i in papers:
            continue
        content = x["content"]
        abstract = content.get("abstract", {}).get("value")
        if abstract:
            papers[i] = dict(title=content["title"]["value"], abstract=abstract)
    for i, x in sorted(papers.items()):
        if not x.get("abstract"):
            continue
        full = x.get("full_text")
        if not isinstance(full, str) or len(full) < 2000:
            full = None
        yield rec(
            i,
            x["title"],
            full or x["abstract"],
            list(by_paper[i].values()),
            url="https://openreview.net/forum?id=" + i,
            arxiv_id=aids.get(i),
            source_type="paper" if full else "abstract",
            snapshot="ResearchArcade"
            if "paper_pdf_link" in x
            else "nhop"
            if "openreview_submission_id" in x
            else "OpenReview",
        )


if __name__ == "__main__":
    save("openreview", reviews())
