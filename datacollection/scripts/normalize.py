from common import *
from itertools import chain


def stampy():
    for url, n, *_ in read(C / "stampy.json"):
        sub = url.split("/")[-1][:-6]

        def items():
            for r in lines(file("stampy", url)):
                b = r.get("text")
                if not isinstance(b, str) or not b.strip() or r.get("error"):
                    continue
                meta = {
                    k: r.get(k)
                    for k in [
                        "url",
                        "authors",
                        "date_published",
                        "tags",
                        "doi",
                        "karma",
                        "source_type",
                        "initial_source",
                    ]
                }
                yield rec(r.get("id") or dig(r.get("url") or b), r["title"], b, **meta, archive=url)

        save("stampy_" + sub.replace(".", "_"), items())


def convert(path):
    out = []
    for x in read(path):
        x["body"] = text((x.pop("contents", None) or {}).get("html", ""))
        x["author"] = (x.pop("user", None) or {}).get("displayName")
        out.append(x)
    return out


def forum(prefix):
    import multiprocessing as mp

    posts = {}
    comments = defaultdict(list)
    seen = set()
    stats = Counter()
    with mp.Pool(8) as pool:
        for which in ("posts", "comments"):
            files = sorted(
                (C / (prefix + "_" + which)).glob(
                    "offset*.data" if prefix == "ea" and which == "comments" else "*.data"
                ),
                reverse=True,
            )
            assert files and any(read(p)["count"] == 0 for p in files[0].parent.glob("*.json")), which
            for page in pool.imap(convert, files):
                for r in page:
                    i = r["_id"]
                    if r["postedAt"] >= "2026-12-18T14:30:00.000Z":
                        continue
                    if which == "posts":
                        posts.setdefault(i, r)
                        continue
                    if i in seen:
                        continue
                    seen.add(i)
                    p = r["postId"]
                    if p not in posts:
                        stats["outside_snapshot"] += 1
                    if not r["body"] or r["deleted"] or r["retracted"]:
                        stats["excluded"] += 1
                        continue
                    comments[p].append(
                        dict(
                            id=i,
                            parent_id=r["parentCommentId"],
                            body=r["body"],
                            karma=r["baseScore"],
                            author=r["author"],
                            postedAt=r["postedAt"],
                            shortform=r["shortform"],
                        )
                    )
    host = "https://www.lesswrong.com" if prefix == "lw" else "https://forum.effectivealtruism.org"

    def docs():
        for i, x in posts.items():
            if not x["body"] and not comments[i]:
                continue
            yield rec(
                i,
                x["title"],
                x["body"],
                list(reversed(comments[i])),
                author=x["author"],
                postedAt=x["postedAt"],
                af=x["af"],
                event=x["isEvent"],
                karma=x["baseScore"],
                declared_comments=x["commentCount"],
                url=host + "/posts/" + i,
            )

    save(prefix + "_archive", docs())

    def others():
        for p, cs in comments.items():
            if p in posts:
                continue
            ids = {c["id"] for c in cs}
            child = defaultdict(list)
            for c in cs:
                child[c["parent_id"]].append(c)
            for c in cs:
                if c["parent_id"] in ids or not c["shortform"]:
                    continue
                stack = list(child[c["id"]])
                out = []
                while stack:
                    q = stack.pop()
                    out.append(q)
                    stack.extend(child[q["id"]])
                yield rec(
                    c["id"],
                    "Shortform · " + (c["author"] or "anonymous"),
                    c["body"],
                    out,
                    author=c["author"],
                    karma=c["karma"],
                    postedAt=c["postedAt"],
                    url=host + "/comments/" + c["id"],
                )

    save(prefix + "_shortform", others())
    print("unique", len(posts), len(seen), stats)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
