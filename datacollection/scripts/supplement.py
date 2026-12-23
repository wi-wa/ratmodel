"""Additional material from bibliographies and published indexes."""

from net import *
from collections import defaultdict


def extra():
    idx = defaultdict(list)
    known = set()
    for f in (D / "raw_data").glob("*.jsonl"):
        for x in lines(f):
            known.add(x["metadata"].get("url"))
    known.update(u for v in read(C / "web_index.json").values() for u in v)
    for r in read(C / "bibliography.json"):
        url = (r.get("url") or "").split("#")[0]
        if not url.startswith("https://") or url in known:
            continue
        p = urlsplit(url)
        if (
            not p.hostname
            or p.hostname
            in (
                "arxiv.org",
                "www.lesswrong.com",
                "www.alignmentforum.org",
                "forum.effectivealtruism.org",
                "openreview.net",
                "youtube.com",
                "www.youtube.com",
                "twitter.com",
                "x.com",
                "youtu.be",
                "github.com",
                "docs.google.com",
                "drive.google.com",
            )
            or len(p.path) < 4
        ):
            continue
        if not re.fullmatch("[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}", p.hostname):
            continue
        idx["bibliography"].append(url)
        known.add(url)
    idx["mind_the_future"] = [
        u
        for u in re.findall(
            "<loc>([^<]+)", get("probes", "https://www.mindthefuture.info/sitemap.xml").decode()
        )
        if "/p/" in u
    ]
    atom(C / "extra_index.json", idx)
    domains = defaultdict(list)
    for urls in idx.values():
        for u in urls:
            domains[urlsplit(u).hostname].append(u)

    def collect(urls):
        failed = 0
        out = []
        for u in urls:
            try:
                out.append([u, len(get("web", u))])
                failed = 0
            except Exception as e:
                out.append([u, 0, str(e)[:160]])
                failed += 1
                if failed >= 3:
                    break
        return out

    for name, v in idx.items():
        print(name, len(v))
    atom(
        C / "extra_status.json",
        sum(parallel(collect, sorted(domains.values(), key=len, reverse=True), 14), []),
    )


if __name__ == "__main__":
    extra()
