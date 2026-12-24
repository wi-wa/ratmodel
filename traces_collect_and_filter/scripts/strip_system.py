#!/usr/bin/env python3
"""Delete all system prompts from agentic_mix.jsonl: every system/developer message, and in openthoughts the Terminus
prompt glued to the front of the first user message (everything before "Task Description:"). n_tokens recounted (same
rule as build_agentic_mix.py). No rows dropped. The original is kept as IN.with_system.jsonl until the user deletes it.
Also rewrites the kimi-grid square files' `turn` (message index) for the new message lists.
  python strip_system.py agentic_mix/agentic_mix.jsonl mix_squares
"""
import glob, json, os, sys, collections
from multiprocessing import Pool
from local_config import get

TOKENIZER = os.path.join(get("BIRGET_ROOT"), "traces/K2-Horizon-3.7B/tokenizer.json")
MIX, SQ = sys.argv[1], sys.argv[2]
SRC = MIX.replace(".jsonl", ".with_system.jsonl")
TD = "Task Description:"


def count(tok, msgs, tools):
    parts = [json.dumps(tools, ensure_ascii=False)] if tools else []
    for m in msgs:
        parts += [m["role"], m.get("reasoning_content") or "", m.get("content") or ""]
        for c in m.get("tool_calls") or []:
            parts += [c["function"]["name"] or "", c["function"]["arguments"] or ""]
    return len(tok.encode("\n".join(parts), add_special_tokens=False).ids)


def blocks():
    size = os.path.getsize(SRC); step = 64 << 20
    return [(i, s, min(s + step, size) - 1) for i, s in enumerate(range(0, size, step))]


def work(b):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    i, s, e = b; st = collections.Counter(); shift = {}
    out = os.path.join(os.path.dirname(MIX), f".strip_part{i:04d}")
    with open(SRC, "rb") as f, open(out, "w") as fo:
        if s: f.seek(s - 1); f.readline()
        while f.tell() <= e:
            line = f.readline()
            if not line: break
            d = json.loads(line); src = d["source"]; old = d["messages"]; n0 = d["n_tokens"]
            keep = [j for j, m in enumerate(old) if m["role"] not in ("system", "developer")]
            new = [old[j] for j in keep]
            if src == "openthoughts" and new and new[0]["role"] == "user":
                c = new[0]["content"] or ""; k = c.find(TD)
                if k > 0: new[0]["content"] = c[k:]; st[src + " prefix_stripped"] += 1
                else: st[src + " no_prefix_found"] += 1
            st[src + " rows"] += 1; st[src + " system_msgs"] += len(old) - len(new)
            d["messages"] = new; d["n_tokens"] = count(tok, new, d["tools"])
            st[src + " tok_before"] += n0; st[src + " tok_after"] += d["n_tokens"]; st[src + " rows_le_1k_after"] += d["n_tokens"] <= 1000
            shift[f"{src}|{d['id']}"] = {j: q for q, j in enumerate(keep)}
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    return i, st, shift


if __name__ == "__main__":
    if not os.path.exists(SRC):
        os.rename(MIX, SRC)
    need = {}
    for p in glob.glob(os.path.join(SQ, "token_traces_*.jsonl")):
        for l in open(p):
            r = json.loads(l); need[f"{r['src']}|{r['id']}"] = None
    tot = collections.Counter(); maps = {}; parts = []
    with Pool(64) as pool:
        for i, st, sh in pool.imap_unordered(work, blocks()):
            tot.update(st); parts.append(i); maps.update({k: v for k, v in sh.items() if k in need})
    with open(MIX + ".tmp", "wb") as fo:
        for i in sorted(parts):
            p = os.path.join(os.path.dirname(MIX), f".strip_part{i:04d}")
            with open(p, "rb") as f:
                while True:
                    buf = f.read(64 << 20)
                    if not buf: break
                    fo.write(buf)
            os.remove(p)
    os.replace(MIX + ".tmp", MIX)
    for p in glob.glob(os.path.join(SQ, "token_traces_*.jsonl")):
        rows = [json.loads(l) for l in open(p)]
        for r in rows: r["turn"] = maps[f"{r['src']}|{r['id']}"][r["turn"]]
        open(p, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    st = os.path.join(os.path.dirname(MIX), "strip_system_stats.json")
    json.dump(dict(tot), open(st, "w"), indent=1)
    for k, v in sorted(tot.items()): print(k, v)
    print("done", sum(v for k, v in tot.items() if k.endswith(" rows")), "rows")
