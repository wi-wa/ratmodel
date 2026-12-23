"""Find public posts referenced by comments but absent from the new-posts feed."""

from common import *
from urllib.parse import urlencode


def missed(prefix):
    pids = {x["_id"] for f in (C / (prefix + "_posts")).glob("*.data") for x in read(f)}
    ids = set()
    for f in (C / (prefix + "_comments")).glob("*.data"):
        for x in read(f):
            if x["postId"] and x["postId"] not in pids and not x.get("shortform"):
                ids.add(x["postId"])
    print(prefix, len(ids))
    host = "www.lesswrong.com" if prefix == "lw" else "forum-bots.effectivealtruism.org"
    part = sorted(ids)
    found = {}
    for j in range(0, len(part), 10):
        sub = part[j : j + 10]
        q = (
            "{"
            + " ".join(
                f'p{n}:post(input:{{selector:{{_id:"{k}"}}}}){{result{{_id title postedAt af isEvent shortform debate baseScore user{{displayName}} contents{{html}}}}}}'
                for n, k in enumerate(sub)
            )
            + "}"
        )
        try:
            a = orjson.loads(
                get("forum_pages", "https://" + host + "/graphql?" + urlencode({"query": q}))
            )
        except Exception as e:
            print(type(e).__name__)
            break
        for v in (a.get("data") or {}).values():
            r = (v or {}).get("result")
            if not r or r.get("shortform") or not r.get("postedAt"):
                continue
            found[r["_id"]] = r
    atom(C / (prefix + "_other.json"), found)
    print(prefix, "extra", len(found))


def extras(prefix):
    found = read(C / (prefix + "_other.json"))
    cm = defaultdict(dict)
    for f in sorted((C / (prefix + "_comments")).glob("*.data")):
        for x in read(f):
            p = x["postId"]
            if p not in found or x["deleted"] or x["retracted"]:
                continue
            i = x["_id"]
            b = text((x.get("contents") or {}).get("html", ""))
            if not b or x["postedAt"] >= "2026-12-18T14:30:00.000Z":
                continue
            cm[p][i] = dict(
                id=i,
                parent_id=x.get("parentCommentId"),
                body=b,
                author=(x.get("user") or {}).get("displayName"),
                karma=x.get("baseScore"),
                postedAt=x["postedAt"],
            )
    host = "https://www.lesswrong.com" if prefix == "lw" else "https://forum.effectivealtruism.org"
    for k, x in found.items():
        if x["postedAt"] >= "2026-12-18T14:30:00.000Z":
            continue
        yield rec(
            k,
            x["title"],
            text((x.get("contents") or {}).get("html", "")),
            list(cm[k].values()),
            author=(x.get("user") or {}).get("displayName"),
            postedAt=x["postedAt"],
            af=x["af"],
            event=x["isEvent"],
            karma=x["baseScore"],
            debate=x["debate"],
            url=host + "/posts/" + k,
        )


if __name__ == "__main__":
    list(parallel(missed, ["lw", "ea"], 2))
    for prefix in ["lw", "ea"]:
        save(prefix + "_other", extras(prefix))
