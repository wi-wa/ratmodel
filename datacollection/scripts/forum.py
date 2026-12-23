"""Bounded date windows, with overlap at page boundaries and ID deduplication."""

from net import *
from urllib.parse import urlencode
from datetime import datetime, timedelta, timezone


def page(kind, before, size, host, offset=0):
    fields = (
        "_id title af slug postedAt baseScore commentCount isEvent user{displayName} contents{html}"
        if kind == "posts"
        else "_id postedAt postId parentCommentId shortform baseScore retracted deleted user{displayName} contents{html}"
    )
    view = "new" if kind == "posts" else "recentComments"
    q = (
        "{"
        + kind
        + '(input:{terms:{view:"'
        + view
        + '",limit:'
        + str(size)
        + ',before:"'
        + before
        + '"}}){results{'
        + fields
        + "}}}"
    )
    if offset:
        q = q.replace("limit:", f"offset:{offset},limit:")
    url = host + "/graphql?" + urlencode({"query": q})
    data = orjson.loads(get("forum_pages", url, timeout=100))
    if data.get("errors"):
        raise ValueError(data["errors"][0]["message"][:140])
    return data["data"][kind]["results"]


def pull(kind, forum="lw"):
    host = "https://www.lesswrong.com" if forum == "lw" else "https://forum-bots.effectivealtruism.org"
    folder = C / (forum + "_" + kind)
    folder.mkdir(exist_ok=True)
    before = "2026-12-18T14:30:00.000Z"
    size = 200 if kind == "posts" else 1000
    if forum == "ea" and kind == "comments":
        offset = 0
        while True:
            p = folder / f"offset{offset:09d}.data"
            rows = read(p) if p.exists() else page(kind, before, size, host, offset)
            if not rows:
                break
            if offset and rows[0]["_id"] == prev:
                raise ValueError("Repeated page")
            prev = rows[0]["_id"]
            atom(p, orjson.dumps(rows))
            atom(p.with_suffix(".json"), {"count": len(rows), "next": offset + len(rows) - 10})
            if len(rows) < 11:
                break
            offset += len(rows) - 10
        atom(folder / "offset_end.json", {"count": 0, "next": None})
        print("ea comments end", offset)
        return
    count = 0
    while True:
        path = folder / (before.replace(":", "_") + ".json")
        if path.exists():
            idx = read(path)
        else:
            rows = page(kind, before, size, host)
            dates = sorted(r["postedAt"] for r in rows if r.get("postedAt") and r["postedAt"] < before)
            idx = dict(count=len(rows), next=None)
            if dates:
                nxt = dates[0]
                if len(dates) > 1 and dates[0] != dates[-1]:
                    nxt = (
                        (datetime.fromisoformat(nxt.replace("Z", "+00:00")) + timedelta(milliseconds=1))
                        .isoformat(timespec="milliseconds")
                        .replace("+00:00", "Z")
                    )
                    if nxt >= before:
                        nxt = dates[0]
                idx["next"] = nxt
            if rows:
                atom(path.with_suffix(".data"), orjson.dumps(rows))
            if rows and not dates:
                raise ValueError("Cursor did not advance " + before)
            atom(path, idx)
        count += idx["count"]
        if not idx["next"]:
            break
        before = idx["next"]
    print(forum, kind, count)


if __name__ == "__main__":
    pull(*sys.argv[1:])
