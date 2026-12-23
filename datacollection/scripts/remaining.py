"""Resume a publisher queue, including previously missing HTTP responses."""

from refresh import *


def collect(name):
    urls = read(C / "web_index.json")[name]
    last = [0.0]
    delay = [2.9]
    errors = []
    success = [0]
    done = []

    def fetch(u):
        is_ssc = name == "ssc_expansion"

        def call(fn):
            for attempt in range(3):
                if not is_ssc:
                    wait = last[0] + delay[0] - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    last[0] = time.monotonic()
                try:
                    fn(u)
                    success[0] += 1
                    return
                except requests.HTTPError as e:
                    if e.response.status_code != 429 or attempt >= 2:
                        raise
                    delay[0] = min(12, delay[0] * 1.26)

        try:
            if not file("web", u).exists():
                call(lambda v: get("web", v, timeout=125))
            if name == "acx_expansion" and not file("sub_comments", u).exists():
                post = substack(lh.fromstring(file("web", u).read_bytes().decode("utf8", "replace")))
                if post.get("audience") == "everyone" and post.get("comment_count"):
                    call(comments)
            return [u, file("web", u).stat().st_size]
        except Exception as e:
            return [u, 0, str(e)[:145]]

    for result in parallel(fetch, urls, 2) if name == "ssc_expansion" else map(fetch, urls):
        done.append(result)
        if not result[1]:
            errors.append(result)
        if len(done) % 100 == 0:
            atom(C / "web_status" / (name + ".partial"), done)
            print(name, len(done), len(errors), round(delay[0], 1))
        if len(done) >= 4 and all(not x[1] and ("403" in x[-1] or "429" in x[-1]) for x in done[-4:]):
            break
    atom(C / "web_status" / (name + ".json"), done)
    print("end", name, len(done), len(errors))


if __name__ == "__main__":
    list(parallel(collect, sys.argv[1:], 5))
