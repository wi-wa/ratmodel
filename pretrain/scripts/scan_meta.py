"""Print per-source counts of the meta keys and outcome fields of a trace JSONL (one row per conversation).

Used on 8 December 2026 to inspect the agentic trace sets before the cooldown and SFT sets were built.
  python scan_meta.py <file.jsonl>
"""
import json, os, sys, collections
from multiprocessing import Pool
P = sys.argv[1]
def work(ab):
    a, b = ab
    out = collections.defaultdict(lambda: collections.Counter())
    keys = collections.defaultdict(collections.Counter)
    ex = {}
    with open(P, "rb") as f:
        if a:
            f.seek(a - 1)
            if f.read(1) != b"\n": f.readline()
        while f.tell() < b:
            line = f.readline()
            if not line: break
            r = json.loads(line)
            s = r["source"]
            m = r.get("meta")
            if isinstance(m, str):
                try: m = json.loads(m)
                except Exception: m = {"_raw": m[:80]}
            m = m or {}
            for k, v in m.items():
                keys[s][k] += 1
                if k in ("reward", "success", "resolved", "status", "passed", "correct", "score", "outcome", "finish_reason", "label", "exit_status", "is_correct"):
                    out[s][f"{k}={str(v)[:30]}"] += 1
            last = r["messages"][-1]["role"]
            out[s][f"last={last}"] += 1
            out[s]["n"] += 1
            out[s]["tok"] += int(r.get("n_tokens") or 0)
            if s not in ex: ex[s] = json.dumps(m)[:600]
    return {s: dict(c) for s, c in out.items()}, {s: dict(c) for s, c in keys.items()}, ex
size = os.path.getsize(P); st = 64 << 20
jobs = [(a, min(a + st, size)) for a in range(0, size, st)]
tot = collections.defaultdict(collections.Counter); K = collections.defaultdict(collections.Counter); EX = {}
with Pool(48) as p:
    for o, k, e in p.imap_unordered(work, jobs):
        for s, c in o.items(): tot[s].update(c)
        for s, c in k.items(): K[s].update(c)
        for s, v in e.items(): EX.setdefault(s, v)
for s in tot:
    c = tot[s]
    print("==", s, "n", c["n"], "k2 tokens %.3fB" % (c["tok"] / 1e9))
    print("  meta keys:", dict(K[s]))
    print("  ", {k: v for k, v in sorted(c.items(), key=lambda x: -x[1]) if k not in ("n", "tok")} if len(c) < 60 else sorted(c.items(), key=lambda x: -x[1])[:40])
    print("  example meta:", EX[s])
