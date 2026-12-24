#!/usr/bin/env python3
"""Compressed, tracked copies of the run logs: pretrain/run_logs/.

results/ and logs/ stay as they are (git-ignored, never changed by this script). Every file in them is written as
run_logs/<same relative path>.xz (xz -6), except files git already tracks (config copies, live_runs.json,
sft_runs.json, eval_bpb*/, corpora/), the tracker's volatile state files, and the files of runs given with --skip
(a run still going: its step log grows).

- run_logs/SHA256SUMS: sha256 of every original, uncompressed file, by its path relative to pretrain/
  ("results/m1129_134206.jsonl", "logs/slurm-3214775.out"). It is the record of what is contained.
- Byte-identical files are stored once; run_logs/SAME_AS lists "<path>  <stored path>".
- A run summary logs/<id>.json repeats its step log in a "log" array. Where every record of that array is a line of
  the step log in order, and the summary rebuilt from the step log is byte-identical to the original, the array is
  replaced by {"_from_step_log": <path>, "lines": [[first, end), ...]}; `unpack` puts it back. Otherwise the summary
  is stored whole.

  python3 scripts/pack_logs.py pack [--skip ID ...]   # add new or changed files (default skip: the running run)
  python3 scripts/pack_logs.py check                  # every stored file restores to its SHA256SUMS hash
  python3 scripts/pack_logs.py unpack <outdir>        # restore the originals under <outdir>/results, <outdir>/logs
  python3 scripts/pack_logs.py scan [paths ...]       # look for credentials, private hosts, e-mail addresses

When the December run has ended: `pack --skip none`, then `check`, `scan`, commit run_logs/.
"""
import argparse
import hashlib
import json
import lzma
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # pretrain/
OUT = os.path.join(HERE, "run_logs")
SUMS = os.path.join(OUT, "SHA256SUMS")
SAME = os.path.join(OUT, "SAME_AS")
ROOTS = ("results", "logs")
DEFAULT_SKIP = ["m1223_204517"]  # the December run, running on 24 Dec 2026

TRACKED = re.compile(r"^results/([^/]+\.config\.json|live_runs\.json|sft_runs\.json|eval_bpb[^/]*/.*|corpora/.*)$")
VOLATILE = {"results/.backup_status.json", "results/.live_runs.lock", "results/.tracker.pid",
            "results/live_states.json", "results/sft_states.json"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_sums(path):
    d = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                h, p = line.rstrip("\n").split("  ", 1)
                d[p] = h
    return d


def write_sums(path, d, fmt="{h}  {p}\n"):
    with open(path + ".tmp", "w") as f:
        for p in sorted(d):
            f.write(fmt.format(h=d[p], p=p))
    os.replace(path + ".tmp", path)


def skipped_names(skip):
    """Files of the runs in `skip`: <id>.* in results/ and logs/, slurm-<job>.out of their jobs."""
    if not skip:
        return lambda p: False
    jobs = set()
    try:
        for e in json.load(open(os.path.join(HERE, "results/live_runs.json"))):
            if e["id"] in skip:
                jobs.update(str(e.get("job", "")).split(","))
    except FileNotFoundError:
        pass
    jobs.discard("")

    def f(p):
        b = os.path.basename(p)
        if any(b.startswith(i + ".") or b.startswith(i + "_") for i in skip):
            return True
        m = re.match(r"slurm-(\d+)\.out$", b)
        return bool(m and m.group(1) in jobs)
    return f


def sources(skip):
    is_skipped = skipped_names(skip)
    out = []
    for r in ROOTS:
        for dp, dn, fn in os.walk(os.path.join(HERE, r)):
            dn.sort()
            for n in sorted(fn):
                p = os.path.relpath(os.path.join(dp, n), HERE)
                if TRACKED.match(p) or p in VOLATILE or is_skipped(p):
                    continue
                out.append(p)
    return out


def step_log_for(rid):
    for c in ("results/%s.jsonl" % rid, "logs/%s.jsonl" % rid, "results/sft/%s.jsonl" % rid):
        if os.path.exists(os.path.join(HERE, c)):
            return c
    return None


def dump_summary(d):
    return json.dumps(d, indent=1)


def strip_summary(p, raw):
    """The summary with its "log" array replaced by line ranges of its step log, or None if not exactly rebuildable."""
    m = re.match(r"logs/(m\d{4}_\d{6})\.json$", p)
    if not m:
        return None
    try:
        d = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("log"), list):
        return None
    sp = step_log_for(m.group(1))
    if not sp:
        return None
    lines = [l for l in open(os.path.join(HERE, sp)).read().split("\n") if l.strip()]
    keys = [json.dumps(json.loads(l)) for l in lines]
    want = [json.dumps(r) for r in d["log"]]
    idx, j = [], 0
    for w in want:
        while j < len(keys) and keys[j] != w:
            j += 1
        if j == len(keys):
            return None
        idx.append(j)
        j += 1
    ranges = []
    for i in idx:
        if ranges and ranges[-1][1] == i:
            ranges[-1][1] = i + 1
        else:
            ranges.append([i, i + 1])
    s = dict(d)
    s["log"] = {"_from_step_log": sp, "lines": ranges, "nl": raw.endswith(b"\n")}
    if rebuild_summary(json.dumps(s, indent=1).encode(), HERE) != raw:
        return None
    return json.dumps(s, indent=1).encode()


def rebuild_summary(stripped, base):
    d = json.loads(stripped)
    ref = d["log"]
    lines = [l for l in open(os.path.join(base, ref["_from_step_log"])).read().split("\n") if l.strip()]
    d["log"] = [json.loads(lines[i]) for a, b in ref["lines"] for i in range(a, b)]
    return (dump_summary(d) + ("\n" if ref.get("nl") else "")).encode()


def _pack_one(p):
    raw = open(os.path.join(HERE, p), "rb").read()
    body = raw
    stripped = strip_summary(p, raw)
    if stripped is not None:
        body = stripped
    dst = os.path.join(OUT, p + ".xz")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    data = lzma.compress(body, preset=6)
    with open(dst + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dst + ".tmp", dst)
    return p, sha(raw), len(raw), len(data), stripped is not None


def cmd_pack(a):
    skip = [] if a.skip == ["none"] else (a.skip if a.skip is not None else DEFAULT_SKIP)
    os.makedirs(OUT, exist_ok=True)
    sums, same = read_sums(SUMS), read_sums(SAME)  # SAME_AS: "<path>  <stored path>" (same format)
    src = sources(skip)
    by_hash = {}
    for p in sorted(sums):
        if p not in same:
            by_hash.setdefault(sums[p], p)
    todo, n_same = [], 0
    for p in src:
        h = sha(open(os.path.join(HERE, p), "rb").read())
        if sums.get(p) == h and (p in same or os.path.exists(os.path.join(OUT, p + ".xz"))):
            continue
        if h in by_hash and by_hash[h] != p:
            sums[p], same[p] = h, by_hash[h]
            n_same += 1
            continue
        todo.append(p)
    print("%d sources, %d to compress, %d stored once already" % (len(src), len(todo), n_same))
    tot_in = tot_out = n_strip = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for p, h, n_in, n_out, st in ex.map(_pack_one, todo, chunksize=4):
            sums[p] = h
            same.pop(p, None)
            by_hash.setdefault(h, p)
            tot_in += n_in
            tot_out += n_out
            n_strip += st
    write_sums(SUMS, sums)
    write_sums(SAME, same, "{p}  {h}\n") if same else (os.path.exists(SAME) and os.remove(SAME))
    print("compressed %.1f MiB -> %.1f MiB; %d summaries stored without their log array" %
          (tot_in / 2**20, tot_out / 2**20, n_strip))


def _restore(p, same, base_out):
    """Bytes of the original file p, from the stored copy (summaries rebuilt against base_out's step logs)."""
    q = same.get(p, p)
    body = lzma.decompress(open(os.path.join(OUT, q + ".xz"), "rb").read())
    if re.match(r"logs/m\d{4}_\d{6}\.json$", q):
        try:
            d = json.loads(body)
        except ValueError:
            d = None
        if isinstance(d, dict) and isinstance(d.get("log"), dict) and "_from_step_log" in d["log"]:
            body = rebuild_summary(body, base_out)
    return body


def cmd_unpack(a):
    sums, same = read_sums(SUMS), read_sums(SAME)
    first = sorted(sums, key=lambda p: bool(re.match(r"logs/m\d{4}_\d{6}\.json$", p)))  # step logs before summaries
    bad = 0
    for p in first:
        body = _restore(p, same, a.out)
        if sha(body) != sums[p]:
            print("MISMATCH", p)
            bad += 1
        dst = os.path.join(a.out, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "wb").write(body)
    print("%d files restored, %d mismatches" % (len(first), bad))
    sys.exit(1 if bad else 0)


def cmd_check(a):
    import tempfile
    with tempfile.TemporaryDirectory(dir=a.tmp) as t:
        a.out = t
        cmd_unpack(a)


PATTERNS = [
    (r"hf_[A-Za-z0-9]{30,}", "Hugging Face token"),
    (r"\bsk-[A-Za-z0-9_\-]{20,}", "API key (sk-)"),
    (r"\bgh[pousr]_[A-Za-z0-9]{30,}", "GitHub token"),
    (r"\bAKIA[0-9A-Z]{16}\b", "AWS key"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key"),
    (r"\b(api[_-]?key|secret|passw(or)?d|auth[_-]?token|access[_-]?token)\b\s*[:=]\s*['\"]?[A-Za-z0-9/+_\-]{12,}", "secret assignment"),
    (r"[a-z][a-z0-9+.\-]*://[^/\s:@'\"]+:[^/\s@'\"]+@", "URL with credentials"),
    (r"\.ts\.net\b", "tailnet host"),
    (r"\btailnet\b", "tailnet mention"),
    (r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", "e-mail address"),
    (r"modal\.com/apps/", "Modal app link (holds the workspace name)"),
    (r"wandb\.ai/", "wandb link (holds the account name)"),
]


def private_patterns():
    """The private values of scripts/local.env (README "Local values") as literal patterns: the Slurm account, the user
    name (the last folder of $PROJECT and $BIRGET_DATA), the page host. None when the file is missing."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import local_values
    vals = {}
    for n, what in (("ACCOUNT", "cluster account"), ("PAGE_HOST", "page host")):
        try:
            vals[local_values.get(n)] = what
        except SystemExit:
            pass
    for n in ("PROJECT", "BIRGET_DATA"):
        try:
            vals[os.path.basename(local_values.get(n).rstrip("/"))] = "user name"
        except SystemExit:
            pass
    return [(re.escape(v), w) for v, w in vals.items() if len(v) >= 4]


def scan_bytes(name, b, out):
    t = b.decode("utf-8", "replace")
    for pat, what in PATTERNS + PRIVATE:
        for m in re.finditer(pat, t, re.I if "secret" in what else 0):
            s = t[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")
            out.append((what, name, m.group(0)[:80], s))


PRIVATE = []


def cmd_scan(a):
    global PRIVATE
    PRIVATE = private_patterns()
    out = []
    if a.paths:
        for root in a.paths:
            for dp, dn, fn in os.walk(root) if os.path.isdir(root) else [(os.path.dirname(root), [], [os.path.basename(root)])]:
                for n in fn:
                    p = os.path.join(dp, n)
                    b = open(p, "rb").read()
                    if p.endswith(".xz"):
                        b = lzma.decompress(b)
                    scan_bytes(p, b, out)
    else:
        sums, same = read_sums(SUMS), read_sums(SAME)
        for p in sorted(sums):
            if p in same:
                continue
            scan_bytes(p, lzma.decompress(open(os.path.join(OUT, p + ".xz"), "rb").read()), out)
    for what, name, hit, ctx in out:
        print("%s | %s | %s | ...%s..." % (what, name, hit, ctx))
    print("%d findings" % len(out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack")
    p.add_argument("--skip", nargs="*", help="run ids whose files are left out (default: %s; 'none': none)" % DEFAULT_SKIP)
    p.add_argument("--jobs", type=int, default=4)
    p = sp.add_parser("unpack")
    p.add_argument("out")
    p = sp.add_parser("check")
    p.add_argument("--tmp", default=None)
    p = sp.add_parser("scan")
    p.add_argument("paths", nargs="*")
    a = ap.parse_args()
    {"pack": cmd_pack, "unpack": cmd_unpack, "check": cmd_check, "scan": cmd_scan}[a.cmd](a)


if __name__ == "__main__":
    main()
