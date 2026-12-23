"""Immutable, resumable HTTP receipts. Cache public documents only."""

import concurrent.futures as cf, os, re, hashlib, threading, time, sys, json, tempfile
from pathlib import Path
from urllib.parse import urlsplit, urljoin
import requests, orjson

D = Path(__file__).resolve().parents[1]
S = D.parent / "synthetic_articles"
C = D / "downloads"
V = D / "corpus_v2"


def dig(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def atom(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(
            content if isinstance(content, bytes) else orjson.dumps(content, option=orjson.OPT_INDENT_2)
        )
    os.replace(f.name, path)


def lines(path):
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                yield orjson.loads(line)


def put(f, x):
    f.write(orjson.dumps(x) + b"\n")


def read(path):
    return orjson.loads(path.read_bytes())


sessions = threading.local()
lock = threading.Lock()
limits = {}
next_at = {}


def file(name, url):
    k = dig(url)
    return C / name / k[:2] / k


def get(name, url, timeout=45, force=False):
    path = file(name, url)
    if path.exists() and not force:
        return path.read_bytes()
    host = urlsplit(url).hostname
    assert host and urlsplit(url).scheme in ("https", "http")
    with lock:
        sem = limits.setdefault(
            host,
            threading.BoundedSemaphore(
                4 if host in ("huggingface.co", "raw.githubusercontent.com") else 2
            ),
        )
    with sem:
        if not hasattr(sessions, "s"):
            sessions.s = requests.Session()
        with lock:
            wait = next_at.get(host, 0) - time.monotonic()
            interval = (
                3.1
                if host in ["arxiv.org", "export.arxiv.org"]
                else 0.25
                if host
                in [
                    "www.lesswrong.com",
                    "forum.effectivealtruism.org",
                    "forum-bots.effectivealtruism.org",
                    "sl4.org",
                ]
                else 0.12
            )
            next_at[host] = time.monotonic() + max(wait, 0) + interval
        if wait > 0:
            time.sleep(wait)
        r = sessions.s.get(
            url,
            timeout=(12, timeout),
            headers={"User-Agent": "ResearchArchive/1.0 (public corpus indexing)"},
        )
        if r.status_code == 429:
            with lock:
                next_at[host] = max(
                    next_at[host],
                    time.monotonic()
                    + int(
                        r.headers.get("retry-after", "45")
                        if r.headers.get("retry-after", "").isdigit()
                        else 45
                    ),
                )
        r.raise_for_status()
        if not r.content:
            raise ValueError("empty response")
        if b"captcha" in r.content[:800].lower() and len(r.content) < 18000:
            raise ValueError("access challenge")
        atom(path, r.content)
        return r.content


def parallel(func, items, n=12):
    with cf.ThreadPoolExecutor(n) as pool:
        yield from pool.map(func, items)


def batch(name, items, n=12):
    items = list(dict.fromkeys(items))

    def fetch(url):
        try:
            b = get(name, url, timeout=120)
            return [url, len(b)]
        except Exception as e:
            return [url, 0, str(e)[:190]]

    out = list(parallel(fetch, items, n))
    atom(C / (name + ".json"), out)
    print(name, len(out), sum(bool(x[1]) for x in out), sum(x[1] for x in out), flush=True)
    return out
