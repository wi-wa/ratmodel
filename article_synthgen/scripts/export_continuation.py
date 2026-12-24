"""Reconstruct, screen, export and independently read back the evidence run."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import io
import multiprocessing as mp
from pathlib import Path
import re

import orjson as j

from continuation_data import (EXCLUSION_HASH, MODEL, PROMPT_HASH, REVISION, TOKENIZER_HASH,
                               encoder, evidence, identifier, public_source, readonly, require,
                               rows, sha, text_key)
from hf_read import BASE, OPTIONAL_GROUP, REVIEWED, Dataset, RawIndex
from v2_continue import VERSION, request
from v2_inputs import EMAIL, PHONE, grams, load_validation
from build_sft_mix1_pools import raw_text

# No matches or rejected texts in public outputs. All rules are applied to each
# row independently, with a fixed priority for mutually exclusive drop counts.
PRIORITY = ("editorial_reference", "editorial_metadata", "held_metadata", "held_prior",
            "held_article_parent", "held_raw_overlap", "held_output_overlap",
            "contact", "secret", "exact_published", "exact_candidate",
            "published_containment", "candidate_containment")
EDITORIAL = re.compile(r"editorial (?:brief|assignment)\b", re.I)
EDITORIAL_MORE = re.compile(r"\beditorial[\s_\-*]+(?:brief|assignment)s?\b", re.I)
OTHER_PHONE = re.compile(r"(?<!\d)(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)")
SECRET = re.compile(
    rb"(?:\bhf_[A-Za-z0-9]{24,}|\bsk-(?:proj-|or-v1-|ant-api\d+-)?[\w-]{28,}|"
    rb"gh[pours]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    rb"AIza[\w-]{32,}|xox[baprs]-[\w-]{18,}|sk_live_\w{16,}|glpat-[\w-]{16,}|"
    rb"-----BEGIN [A-Z ]{0,32}(?:PRIVATE|SECRET) KEY|eyJ[\w-]{10,}\.eyJ[\w.-]{20,}|"
    rb"(?i:bearer\s+[\w.~+/=-]{20,}|(?:[a-z]{2,12}://)[^/@\s:]{1,50}:[^/@\s]{4,100}@|"
    rb"(?:api[-_ ]?key|access[-_ ]?token|auth[-_ ]?token|client[-_ ]?secret|secret[-_ ]?key|"
    rb"password|passwd|[?&](?:sig(?:nature)?|token|x-amz-signature|x-goog-signature))"
    rb"[\s\\'\x22]{0,6}[:=][\s\\'\x22]{0,6}[\w%+./=-]{8,}))")
RAW = ENC = None
VALIDATION = set()
EXCLUDED = set()


def init_data(args):
    global RAW, ENC, VALIDATION, EXCLUDED
    require(VERSION == PROMPT_HASH, "Writer templates have changed")
    ENC = encoder(args.validation / "tokenizer.json")
    VALIDATION = load_validation(args.validation, ENC)
    exclude = args.excluded.read_bytes()
    require(sha(exclude) == EXCLUSION_HASH, "Wrong canonical exclusion manifest")
    EXCLUDED = set(j.loads(exclude))
    RAW = RawIndex(Dataset(args.hf, BASE, workers=args.download_workers))
    require(len(RAW.records) == 238075 and len(RAW.held) == 2885, "Unexpected base release")


def writer_messages(row, documents):
    """The ordered evidence and ordered assignment reproduce the two messages."""
    require(row["prompt_version"] == VERSION, "Wrong prompt version")
    require(row["article_type"] == row["assignment"]["kind"], "Assignment mismatch")
    require(len(row["sources"]) == (2 if row["article_type"] == "synthesis" else 1),
            "Wrong number of sources")
    parts = [dict(evidence=evidence(src, documents.record(src["source_id"])))
             for src in row["sources"]]
    return request({"parts": parts}, "write", row["assignment"])["messages"]


@lru_cache(2048)
def raw_overlap(cid):
    # Same depth-first title/body/comment rendering as the run23 loader.
    return not VALIDATION.isdisjoint(grams(raw_text(RAW.record(cid))))


def flags(row):
    reasons = set()
    if EDITORIAL.search(row["text"]):
        reasons.add("editorial_reference")
    elif EDITORIAL_MORE.search(row["text"]) or any(
            EDITORIAL_MORE.search(v) for v in row["assignment"].values()):
        reasons.add("editorial_metadata")
    for source in row["sources"]:
        cid = source["source_id"]
        if cid in RAW.held:
            reasons.add("held_metadata")
        if cid in EXCLUDED:
            reasons.add("held_prior")
        if raw_overlap(cid):
            reasons.add("held_raw_overlap")
    # A public list address can appear in an archive URL. Only the contact
    # patterns omit source URLs. Keep the full overlap and secret checks.
    content = "\n".join([row["text"], *row["assignment"].values()])
    with_urls = "\n".join([content, *(s["source_url"] or "" for s in row["sources"])])
    if not VALIDATION.isdisjoint(grams(with_urls)):
        reasons.add("held_output_overlap")
    if EMAIL.search(content) or PHONE.search(content) or OTHER_PHONE.search(content):
        reasons.add("contact")
    if SECRET.search(j.dumps(row)):
        reasons.add("secret")
    return reasons


def convert(r, original):
    sources = [public_source(m, RAW.record(m["canonical_id"])) for m in r["inputs"]]
    require(all(m["held_out"] is False for m in r["inputs"]), "Unexpected input split")
    first = sources[0]
    row = dict(id=identifier(r["uid"]), run=REVIEWED, model=MODEL, model_revision=REVISION,
               release=r["release"], source_id=first["source_id"], source=first["source"],
               record_id=first["source_id"], source_url=first["source_url"], url_kind=first["url_kind"],
               body_span=first["body_span"], comment_ids=first["comment_ids"],
               canonical_comment_ids=first["comment_ids"], sources=sources, assignment=r["assignment"],
               article_type=r["article_type"], prompt_version=PROMPT_HASH, model_reviewed=True,
               independent_review_pending=True, training_default=False, token_count=r["tokens"], text=r["text"])
    messages = writer_messages(row, RAW)
    require(messages == original, f"Writer mismatch {row['id']}")
    row["writer_sha256"] = sha(j.dumps(messages))
    require(len(ENC.encode_ordinary(row["text"])) == row["token_count"], "Token count changed")
    return row


def convert_shard(job):
    folder, group = job
    result = []
    with closing(readonly(folder / "ledger.sqlite")) as db:
        for r in group:
            saved, = db.execute("SELECT request FROM attempts WHERE stage='write' AND id=? "
                                "AND result IS NOT NULL", (r["uid"],)).fetchone()
            row = convert(r, j.loads(saved)["messages"])
            result.append((j.dumps(row), flags(row)))
    return result


def input_groups(run, fingerprint):
    from itertools import groupby
    for n, group in groupby(rows(run), key=lambda item: item[0]):
        docs = [r for _, r in group]
        for r in docs:
            fingerprint.update(j.dumps(r))
        yield run / "shards" / f"{n:04d}", docs


def write_json(path, obj):
    with path.open("xb") as f:
        f.write(j.dumps(obj, option=j.OPT_INDENT_2 | j.OPT_APPEND_NEWLINE))


def load_peers(path):
    report = j.loads(path.read_bytes())
    st = report["counts"]
    require(report["base"] == BASE and st["original"] == 1299800 and st["high-yield"] == 2892697,
            "Unexpected comparison corpus")
    reverse = defaultdict(set)
    for reason, hits in report["excluded"].items():
        require(reason in PRIORITY, "Unknown screen")
        for uid in hits:
            reverse[uid].add(reason)
    return report, reverse


def export(args):
    init_data(args)
    fingerprint = hashlib.sha256()
    prepared = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, chunk in enumerate(pool.imap(convert_shard, input_groups(args.run, fingerprint)), 1):
            prepared.extend(chunk)
            if i % 10 == 0:
                print("Writer messages verified", i, len(prepared), flush=True)
    peers, by_id = load_peers(args.peer_report)
    require(peers["input_sha256"] == fingerprint.hexdigest(), "Comparison inputs changed")
    info = dict(run=REVIEWED, base_revision=BASE, model=MODEL, model_revision=REVISION,
                prompt_version=PROMPT_HASH, tokenizer="Mix v3 32K encode_ordinary(text)",
                tokenizer_sha256=TOKENIZER_HASH, input_sha256=fingerprint.hexdigest(),
                input_rows=len(prepared), rows=0, tokens=0, two_parent_rows=0,
                contact_fields=["text", "assignment"], files=[])
    drops, hits, private = Counter(), Counter(), {}
    chunk = bytearray()
    count = 0

    def flush():
        nonlocal count
        if not count:
            return
        name = f"data/{OPTIONAL_GROUP}/{REVIEWED}-{len(info['files']):05}.jsonl"
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(chunk)
        info["files"].append(dict(path=name, bytes=len(chunk), sha256=sha(chunk), rows=count))
        chunk.clear()
        count = 0

    for line, reasons in prepared:
        row = j.loads(line)
        reasons.update(by_id.pop(row["id"], ()))
        if reasons:
            ordered = [r for r in PRIORITY if r in reasons]
            hits.update(ordered)
            drops[ordered[0]] += 1
            private[row["id"]] = ordered
            continue
        if len(chunk) + len(line) + 1 > 128 * 1024 * 1024:
            flush()
        chunk.extend(line)
        chunk.append(10)
        count += 1
        info["rows"] += 1
        info["tokens"] += row["token_count"]
        info["two_parent_rows"] += int(len(row["sources"]) == 2)
    flush()
    require(not by_id and info["rows"] + sum(drops.values()) == 75014, "Unaccounted decisions")
    info.update(dropped_by_first_reason={k:drops[k] for k in PRIORITY},
                hits_including_overlaps={k:hits[k] for k in PRIORITY},
                comparison=peers["counts"])
    write_json(args.decisions, private)
    write_json(args.output / "manifest.json", info)
    print(j.dumps(info).decode())


def arguments(parser):
    parser.add_argument("--hf", type=Path, help="Optional local copy of the base HF revision")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--excluded", type=Path, required=True)
    parser.add_argument("--peer-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True, help="Private file outside release")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--download-workers", type=int, default=4)
    return parser


if __name__ == "__main__":
    export(arguments(argparse.ArgumentParser(description=__doc__)).parse_args())
