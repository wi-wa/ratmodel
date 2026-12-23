"""Fill gaps in public newsletters with backoff, then fetch public ACX discussions."""

from extract import substack
from common import *


def comments(u):
    p = file("web", u)
    if not p.exists():
        return
    post = substack(lh.fromstring(p.read_bytes().decode("utf8", "replace")))
    if not post.get("id") or post.get("audience") != "everyone" or not post.get("comment_count"):
        return
    target = file("sub_comments", u)
    if target.exists():
        return
    url = (
        "https://www.astralcodexten.com/api/v1/post/"
        + str(post["id"])
        + "/comments?all_comments=true&sort=oldest"
    )
    raw = get("acx_trees", url, timeout=120)
    data = orjson.loads(raw)
    if "comments" not in data:
        raise ValueError("Unexpected discussion format")
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        os.link(file("acx_trees", url), target)


def run(only):
    idx = {**read(C / "web_index.json"), **read(C / "extra_index.json")}
    if not idx["mind_the_future"]:
        raise ValueError

    def fetch(name):
        log = []
        slow = 1.5
        pause = 0
        for u in idx[name]:
            if name != "acx_expansion" and file("web", u).exists():
                continue
            if name == "acx_expansion" and file("sub_comments", u).exists():
                continue
            if not file("web", u).exists() or name == "acx_expansion":
                if pause > time.monotonic():
                    time.sleep(pause - time.monotonic())
            for attempt in range(3):
                try:
                    get("web", u)
                    if name == "acx_expansion":
                        comments(u)
                    log.append([u, "ok"])
                    break
                except requests.HTTPError as e:
                    code = e.response.status_code
                    if code == 429 and attempt < 2:
                        slow = min(14, slow * 1.45)
                        continue
                    log.append([u, code])
                    break
                except Exception as e:
                    log.append([u, type(e).__name__])
                    break
            pause = time.monotonic() + slow
            if len(log) >= 3 and all(x[-1] in (403, 429) for x in log[-3:]):
                break
        atom(C / "refresh" / (name + ".json"), log)
        print(name, len(log), Counter(row[1] for row in log))

    list(parallel(fetch, only, 4))


if __name__ == "__main__":
    run(sys.argv[1:])
