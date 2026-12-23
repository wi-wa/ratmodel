"""Anchored deduplication. Only direct matches to a representative can merge."""

from common import *
import heapq, xxhash, sqlite3, multiprocessing as mp
from urllib.parse import parse_qsl, urlencode
from functools import lru_cache

STORIES = {
    "project_lawful",
    "hpmor",
    "flashes",
    "luminosity",
    "radiance",
    "unsong",
    "metropolitan_man",
    "alicorn",
}


def uid(s, k):
    return dig(orjson.dumps([s, k]))[:32]


def article_url(u):
    try:
        p = urlsplit(u)
    except ValueError:
        return ""
    if not p.hostname or not p.path.strip("/") and not p.query:
        return ""
    host = p.hostname.lower().removeprefix("www.")
    qs = sorted(
        (k, v)
        for k, v in parse_qsl(p.query)
        if not k.startswith("utm_") and k not in {"ref", "source", "share", "fbclid"}
    )
    path = p.path.rstrip("/")
    if path in ["/archive", "/blog", "/index.html", "/research", "/publications", "/about"] and not qs:
        return ""
    return host + path + ("?" + urlencode(qs) if qs else "")


def key_of(s, r):
    m = r["metadata"]
    u = m.get("url") or ""
    if s in STORIES or m.get("source_type") == "mail":
        return ""
    mid = m.get("lesswrong_post_id")
    if s in ["lesswrong", "alignment_forum", "lw_archive"]:
        mid = r["id"]
    if mid:
        return "lw:" + str(mid)
    match = re.search(
        r"(?:^|//)(?:www\.)?(lesswrong\.com|alignmentforum\.org|forum\.effectivealtruism\.org)/posts/([A-Za-z0-9]+)",
        u,
    )
    if match:
        return ("ea:" if "effective" in match[1] else "lw:") + match[2]
    pid = re.search(r"(?:^|arxiv.org/(?:abs|pdf|html)/)(\d{4}\.\d{4,5})", str(m.get("arxiv_id") or u))
    if pid:
        return "arxiv:" + pid[1]
    if m.get("doi") and isinstance(m.get("doi"), str):
        return "doi:" + m["doi"].strip().lower().split("doi.org/")[-1]
    url = article_url(u)
    return "url:" + url if url else ""


def words(r):
    return norm(r["body"]).split()


def shingles(w):
    return {xxhash.xxh64_intdigest(" ".join(t).encode()) for t in zip(w, w[1:], w[2:], w[3:], w[4:])}


def info(path):
    p = Path(path)
    s = p.stem
    out = []
    pos = 0
    with p.open("rb") as f:
        for line in f:
            r = orjson.loads(line)
            w = words(r)
            n = len(w)
            h = (
                dig(" ".join(unicodedata.normalize("NFKC", r["body"]).casefold().split()))
                if len(r["body"]) >= 120
                else ""
            )
            sketch = heapq.nsmallest(24, shingles(w)) if n >= 80 else []
            out.append((r["id"], pos, len(line), key_of(s, r), h, n, norm(r["title"])[:400], sketch))
            pos += len(line)
    return s, out


def inputs():
    old = sorted(
        (D / "raw_data").glob("*.jsonl"),
        key=lambda f: (f.stem != "lesswrong", f.stem != "alignment_forum", f.stem),
    )
    new = sorted(
        N.glob("*.jsonl"),
        key=lambda f: (
            f.stem not in ["lw_archive", "ea_archive"],
            f.stem.startswith("stampy_"),
            f.stem in ("openreview", "bibliography"),
            f.stem,
        ),
    )
    assert not ({p.stem for p in old} & {p.stem for p in new})
    return old + new


def scan(f):
    # Fingerprints are reproducible from the immutable inputs and reusable after an incremental download.
    path = C / "fingerprints" / (f.stem + ".json")
    sig = [
        f.stat().st_size,
        f.stat().st_mtime_ns,
        Path(__file__).stat().st_mtime_ns,
        (D / "scripts/common.py").stat().st_mtime_ns,
    ]
    if path.exists():
        data = read(path)
        if data[0] == sig:
            return data[1]
    data = info(f)
    atom(path, orjson.dumps([sig, data]))
    return data


def catalog(out):
    files = inputs()
    paths = {f.stem: f for f in files}
    with mp.get_context("fork").Pool(8) as pool:
        parts = pool.map(scan, files)
    fds = {k: v.open("rb") for k, v in paths.items()}

    def fetch(k):
        s, i = k
        pos, size = loc[k]
        f = fds[s]
        f.seek(pos)
        return orjson.loads(f.read(size))

    @lru_cache(192)
    def hashes(k):
        return shingles(words(fetch(k)))

    loc = {}
    groups = defaultdict(list)
    mapping = {}
    ids = defaultdict(list)
    exact = {}
    sig = defaultdict(list)
    names = defaultdict(list)
    data = {}
    edges = Counter()
    with (out / "aliases.jsonl").open("wb") as fa, (out / "related.jsonl").open("wb") as fr:
        for s, entries in parts:
            for i, pos, size, native, h, n, title, sketch in entries:
                k = (s, i)
                assert k not in loc, k
                loc[k] = (pos, size)
                rep = None
                reason = "anchor"
                if native:
                    for b in ids[native]:
                        other = data[b][1]
                        common_title = (title == other and len(title) >= 5) or (
                            min(len(title), len(other)) >= 12
                            and (title.startswith(other) or other.startswith(title))
                        )
                        if not native.startswith("url:") or common_title:
                            rep = b
                            reason = "native" if not native.startswith("url:") else "url_title"
                            break
                if not rep and h and h in exact:
                    rep = exact[h]
                    reason = "exact_text"
                if not rep and sketch:
                    possible = Counter(b for v in sketch for b in sig.get(v, ()) if len(sig[v]) <= 60)
                    candidates = [b for b, nmatch in possible.most_common(12) if nmatch >= 3]
                    if len(title) >= 15:
                        candidates += names.get(title, [])[:4]
                    for b in dict.fromkeys(candidates):
                        if min(n, data[b][0]) < 60:
                            continue
                        x, y = hashes(k), hashes(b)
                        shared = len(x & y)
                        j = shared / max(1, len(x) + len(y) - shared)
                        ct = shared / max(1, min(len(x), len(y)))
                        if j >= 0.95 and min(len(x), len(y)) >= 60:
                            rep = b
                            reason = "shingles_95"
                            break
                        if j >= 0.8 or ct >= 0.9:
                            put(
                                fr,
                                dict(
                                    left=k,
                                    right=b,
                                    jaccard=round(j, 5),
                                    containment=round(ct, 5),
                                    action="review",
                                ),
                            )
                            edges["related"] += 1
                if not rep:
                    rep = k
                    if h:
                        exact[h] = k

                    if len(title) >= 15:
                        names[title].append(k)
                    data[k] = (n, title)
                    for v in sketch:
                        if len(sig[v]) <= 60:
                            sig[v].append(k)
                if native and rep not in ids[native]:
                    ids[native].append(rep)
                groups[rep].append(k)
                mapping[k] = rep
                edges[reason] += 1
                put(
                    fa,
                    dict(
                        source=s,
                        id=i,
                        canonical_id=uid(*rep),
                        match=reason,
                        body_hash=h,
                        identity=native,
                        offset=pos,
                        bytes=size,
                        version=1 if paths[s].parent == D / "raw_data" else 2,
                    ),
                )
            print("indexed", s, len(entries), len(groups), flush=True)
    print("groups", edges, flush=True)
    return groups, fetch, mapping
