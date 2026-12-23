"""Build versioned V2 source views and a non-generating queue of novel evidence."""

from identity import *
from contextlib import ExitStack
from embed import lead

TOPICS = {
    "alignment": r"\b(?:AI safety|AI alignment|align(?:ing|ment) (?:AI|problem|research)|superintelligen\w+|AGI|corrigib\w+|friendly AI|deceptive alignment|alignment tax|AI risk|instrumental convergence|existential risk|value learning|AI control|reward hacking|mechanistic interpretability|scalable oversight|AI governance|artificial general intelligence)\b",
    "ai": r"\b(?:AI|artificial intelligence|machine learning|language models?|neural nets?|LLMs?|GPT-?\d|transformers|deep learning|interpretability|reinforcement learning)\b",
    "rationality": r"\b(?:rational\w*|less ?wrong|probabilit\w*|Bayes\w*|epistem\w*|decision theory|causal\w*|conscious\w*|anthropic\w*|prediction market\w*|evidence|forecast\w*|calibration|game theory|utilitarian\w*|biases|wager|expected utility|cognitive bias|superforecast\w*|transhuman\w*|futur\w*|singularity|mind upload\w*|evolutionary psychology|simulat\w*|philosoph\w*)\b",
    "governance": r"\b(?:regulation|governance|compute policy|safety standards|geopolitic\w*|treaty|coordination problem|international cooperation)\b",
}
TOPICS = {k: re.compile(v, re.I) for k, v in TOPICS.items()}
NOISE = re.compile(
    r"(?i)\b(?:open thread|meet[ -]?up|jobs? (?:board|listing|opening)|we.re hiring|hiring (?:for|a|at)|link ?(?:dump|roundup)|monthly links|links for |apply (?:to|now)|welcome thread|weekly thread|office hours|tickets for|linkpost (?:only|to)|shortform feed)\b"
)


def assess(s, r, declined=False):
    m = r["metadata"]
    body = r["body"]
    title = r["title"]
    kind = m.get("source_type")
    content = title + " " + body[:16000]
    if kind == "mail":
        content += " " + " ".join(c["body"][:500] for c in r["comments"][:10])
    topics = [key for key, rx in TOPICS.items() if rx.search(content)]
    if s in STORIES:
        topics.append("fiction")
    reasons = []
    if declined:
        reasons.append("provider_declined")
    if m.get("deleted") or m.get("retracted"):
        reasons.append("removed")
    if m.get("event") or NOISE.search(title):
        reasons.append("announcement")
    if kind == "abstract":
        reasons.append("abstract_only")
    if (m.get("karma") or 0) < 0:
        reasons.append("negative_karma")
    if s == "jeff_kaufman" and title == "Blog Posts":
        reasons.append("index_page")
    if kind == "transcript" and len(body) < 1800:
        reasons.append("show_notes")
    if s in (
        "cypherpunks",
        "everything_list",
        "extropians",
        "extropy_chat",
        "agi_mail",
        "sl4",
        "ea_archive",
        "ea_shortform",
        "stampy_eaforum",
        "bibliography",
        "jeff_kaufman",
        "zvi_wp",
    ) and not set(topics) & {"ai", "alignment", "rationality"}:
        reasons.append("outside_focus")
    if body.count("�") > max(5, len(body) * 0.003) or re.search(
        r"(?i)\b(?:access denied|you are being rate limited|javascript is disabled|complete the security check|please verify you are human)\b",
        body[:180],
    ):
        reasons.append("extraction")
    if len(body) < 500 and sum(len(c["body"]) for c in r["comments"]) < 500:
        reasons.append("too_short")
    priority = (
        "high"
        if "alignment" in topics
        or s
        in (
            "alignment_forum",
            "redwood_research",
            "metr",
            "miri",
            "openreview",
            "lw_shortform",
            "lesswrong",
        )
        or m.get("af")
        else "standard"
        if topics or s == "lw_archive"
        else "other"
    )
    return dict(
        topics=topics, priority=priority, quality="review" if reasons else "candidate", excluded=reasons
    )


def merge_comments(entries, cid, cmfile, previous):
    comments = {}
    seen_text = {}
    seen_old = set()
    identities = {}
    for (s, i), r in entries:
        alias = {}
        refs = {}
        for c in r["comments"]:
            orig = c["id"]
            key = str(orig)
            target = key
            h = dig(" ".join(c["body"].split()))
            if key in identities and identities[key] != h and key.isnumeric():
                target = s + ":" + key
            if (
                target not in comments
                and len(c["body"]) >= 120
                and h in seen_text
                and seen_text[h][0] != (s, i)
            ):
                target = seen_text[h][1]
            alias[key] = target
            identities.setdefault(key, h)
            if orig in previous:
                seen_old.add(target)
            if target not in comments:
                comments[target] = {**c, "id": target}
                # The original top-level shortform comment became the post body.
                # Its children are now direct replies to the canonical record.
                ref = c.get("parent_id")
                refs[target] = None if s in ("lw_shortform", "ea_shortform") and ref == i else ref
                seen_text[h] = ((s, i), target)
            else:
                for name in ["author", "postedAt", "shortform", "deleted", "retracted"]:
                    if c.get(name) and not comments[target].get(name):
                        comments[target][name] = c[name]
        for k, ref in refs.items():
            x = comments[k]
            x["parent_id"] = alias.get(str(ref)) if ref is not None else None
            if ref is not None and (x["parent_id"] is None or x["parent_id"] == k):
                x.update(missing_parent=True, parent_id=None)
        if alias:
            put(cmfile, dict(source=s, id=i, canonical_id=cid, comments=alias))
    for k, x in comments.items():
        visited = set()
        j = k
        while j is not None:
            if j in visited:
                x.update(parent_id=None, missing_parent=True)
                break
            visited.add(j)
            j = comments[j]["parent_id"]
    return list(comments.values()), seen_old


def branches(cs, covered):
    cm = {
        c["id"]: c
        for c in cs
        if not (c.get("deleted") or c.get("retracted") or c.get("missing_parent"))
        and c["body"].strip() not in ("", "[deleted]", "[removed]")
        and (c.get("karma") or 0) >= 0
    }
    paths = []
    for x in cm:
        ids = []
        chars = 0
        while x in cm and chars <= 32000:
            ids.append(x)
            chars += len(cm[x]["body"])
            x = cm[x].get("parent_id")
        if x is None and chars <= 32000:
            paths.append((len(ids), chars, ids))
    for _, _, ids in sorted(paths, reverse=True):
        fresh = [x for x in ids if x not in covered]
        if len(fresh) >= 2 and sum(len(cm[x]["body"]) for x in fresh) >= 500:
            covered.update(fresh)
            yield "branch", ids[::-1], fresh[::-1]
    for x, c in cm.items():
        if x not in covered and c.get("parent_id") is None and len(c["body"].strip()) >= 1500:
            covered.add(x)
            yield "shortform" if c.get("shortform") else "standalone", [x], [x]


def held(k):
    return int.from_bytes(hashlib.sha1(f"lwraw/{k[0]}/{k[1]}".encode()).digest()[:4], "big") % 100 == 0


def ranges(length, start=0):
    for start in range(start, length, 16000):
        end = min(length, start + 16000)
        if end - start >= 500:
            yield [start, end]


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "sources").mkdir(exist_ok=True)
    groups, fetch, mapping = catalog(out)
    db = sqlite3.connect(f"file:{V}/history.sqlite?mode=ro", uri=True)
    declined = {mapping[(s, i)] for s, i in db.execute("select * from declined") if (s, i) in mapping}
    used = Counter()
    ends = Counter()
    previous = set()
    dialog = Counter()
    for s, i, hi, ids in db.execute(
        "select source,id,hi,comment_ids from samples where kind='pretrain'"
    ):
        key = mapping[(s, i)]
        used[key] += 1
        ends[s, i] = max(ends[s, i], hi)
        previous.update(orjson.loads(ids))
    for s, i, n in db.execute(
        "select source,id,count(*) from samples where kind='sft' group by source,id"
    ):
        dialog[mapping[s, i]] += n
    assert sum(used.values()) == 1299800 and sum(dialog.values()) == 22738
    print("indexed histories", len(used), len(previous), flush=True)
    counts = defaultdict(Counter)
    seen = previous.copy()
    v1 = {f.stem for f in (D / "raw_data").glob("*.jsonl")}
    with ExitStack() as stack:

        def writer(f):
            return stack.enter_context((out / f).open("wb"))

        cmfile = writer("comment_map.jsonl")
        jobs = writer("candidates.jsonl")
        idx = writer("records.jsonl")
        handles = {s: writer("sources/" + s + ".jsonl") for s, i in groups}
        for num, (anchor, keys) in enumerate(groups.items()):
            s, i = anchor
            cid = uid(s, i)
            entries = [(k, fetch(k)) for k in keys]
            r = entries[0][1]
            # The V1 body stays available by byte address even if a fuller mirror is chosen.
            if s not in v1:
                richer = [
                    (k, v)
                    for k, v in entries
                    if v["metadata"].get("source_type") != "abstract"
                    and len(v["body"]) > len(r["body"]) * 1.25
                ]
                if richer:
                    r = max(richer, key=lambda x: len(x[1]["body"]))[1]
            comments, old = merge_comments(entries, cid, cmfile, previous)
            meta = {**r["metadata"]}
            r = dict(r, id=cid, source=s, comments=comments, metadata=meta)
            for k, v in entries:
                for name in [
                    "author",
                    "authors",
                    "karma",
                    "postedAt",
                    "tags",
                    "url",
                    "date_published",
                    "af",
                    "event",
                    "shortform",
                    "doi",
                    "arxiv_id",
                ]:
                    if meta.get(name) in (None, "", []) and v["metadata"].get(name) is not None:
                        meta[name] = v["metadata"][name]
            meta.update(
                anchor_id=i,
                body_sha256=dig(r["body"]),
                aliases=len(keys),
                prior_articles=used[anchor],
                prior_dialogues=dialog[anchor],
                held_out=any(held(k) for k in keys),
            )
            qa = assess(s, r, anchor in declined)
            meta.update(qa)
            f = handles[s]
            pos = f.tell()
            put(f, r)
            put(
                idx,
                dict(
                    canonical_id=cid,
                    source=s,
                    id=i,
                    offset=pos,
                    bytes=f.tell() - pos,
                    embedding_key=dig(lead(r)),
                    prior_articles=used[anchor],
                    prior_dialogues=dialog[anchor],
                    **qa,
                ),
            )
            a = counts[s]
            a["canonical"] += 1
            a["v1_anchors"] += s in v1
            a["comments"] += len(comments)
            a["prior_articles"] += used[anchor]
            a["prior_dialogues"] += dialog[anchor]
            for k in keys:
                counts[k[0]]["input"] += 1
                counts[k[0]]["merged"] += k != anchor
            if anchor in declined:
                a["declined"] += 1
            if qa["excluded"]:
                a["review"] += 1
                if any(
                    x in qa["excluded"]
                    for x in [
                        "provider_declined",
                        "removed",
                        "extraction",
                        "negative_karma",
                        "too_short",
                        "outside_focus",
                    ]
                ):
                    continue
            else:
                a["eligible"] += 1

            def emit(kind, span, chain, fresh):
                ident = dig(orjson.dumps([cid, kind, span, chain]))
                put(
                    jobs,
                    dict(
                        candidate_id=ident,
                        canonical_id=cid,
                        source=s,
                        kind=kind,
                        body_span=span,
                        comment_ids=chain,
                        new_ids=fresh,
                        held_out=meta["held_out"],
                        priority=qa["priority"],
                    ),
                )
                a[kind] += 1

            if not qa["excluded"]:
                # Partial coverage of an anchor is measured only against that exact body.
                start = ends[anchor] if used[anchor] else 0
                if not used[anchor] or (start and len(r["body"]) - start >= 1000):
                    for span in ranges(len(r["body"]), start):
                        emit("tail" if start else "document", span, [], [])
            if comments:
                covered = old | {c["id"] for c in comments if c["id"] in seen}
                for kind, chain, fresh in branches(comments, covered):
                    emit(kind, [0, min(len(r["body"]), 16000)], chain, fresh)
                    seen.update(fresh)
                    a["new_comments"] += len(fresh)
            if num % 25000 == 0:
                print("materialized", num, flush=True)
    atom(out / "counts.json", dict(sorted(counts.items())))
    print("total", sum(counts.values(), Counter()), flush=True)


if __name__ == "__main__":
    build(V / sys.argv[1])
