#!/usr/bin/env python3
"""64 kimi-grid squares per agentic_mix source, each from a different trajectory: one random assistant turn with
non-empty reasoning among the trajectory's first 10 assistant turns (trajectories without one are skipped). Square =
reasoning -> answer, answer = content + each tool call as '<tool_call>{"name": ..., "arguments": ...}</tool_call>' (same
as the Qwen squares); question (display only) = "<source> · turn t of n — <first user message>".
idx: open_swe 2000+, termgrade 3000+, nemotron 4000+, openresearcher 5000+, openthoughts 6000+. turn = message index in
the row's messages; id = the mix row's id. Writes one token_traces jsonl per source (OUT_DIR/token_traces_<src>.jsonl).
  python make_mix_squares.py tokenizer.json agentic_mix/agentic_mix.jsonl OUT_DIR
"""
import json, os, random, sys
from tokenizers import Tokenizer
BASE = dict(open_swe=2000, termgrade=3000, nemotron=4000, openresearcher=5000, openthoughts=6000)
N, FIRST = 64, 10
tok = Tokenizer.from_file(sys.argv[1]); MIX, OUT = sys.argv[2], sys.argv[3]


def pieces(s):
    if not s: return [], []
    e = tok.encode(s, add_special_tokens=False); out, prev = [], 0
    for _, end in e.offsets:
        out.append(s[prev:end] if end > prev else ""); prev = max(prev, end)
    out[-1] += s[prev:]
    assert "".join(out) == s and len(out) == len(e.ids)
    return e.ids, out


def answer(m):
    parts = [m.get("content") or ""]
    for c in m.get("tool_calls") or []:
        f = c["function"]
        try: args = json.loads(f["arguments"])
        except Exception: args = f["arguments"]
        parts.append("<tool_call>" + json.dumps({"name": f["name"], "arguments": args}, ensure_ascii=False) + "</tool_call>")
    return "\n".join(p for p in parts if p)


offs = {s: [] for s in BASE}                                   # pass 1: byte offsets of each source's rows
with open(MIX, "rb") as f:
    while True:
        o = f.tell(); line = f.readline()
        if not line: break
        s = line[:60].decode("utf-8", "ignore").split('"source": "', 1)[1].split('"', 1)[0]
        offs[s].append(o)
rng = random.Random(0)
os.makedirs(OUT, exist_ok=True)
with open(MIX, "rb") as f:
    for s, base in BASE.items():
        cand = offs[s][:]; rng.shuffle(cand); rows = []; skipped = 0
        for o in cand:
            if len(rows) == N: break
            f.seek(o); d = json.loads(f.readline())
            asst = [j for j, m in enumerate(d["messages"]) if m["role"] == "assistant"]
            ok = [j for j in asst[:FIRST] if (d["messages"][j].get("reasoning_content") or "").strip()]
            if not ok:
                skipped += 1; continue
            j = rng.choice(ok); m = d["messages"][j]
            rid, rp = pieces(m["reasoning_content"]); aid, ap_ = pieces(answer(m))
            user = next((x.get("content") or "" for x in d["messages"] if x["role"] == "user"), "")
            q = f"{s} · turn {asst.index(j) + 1} of {len(asst)} — {user[:1500]}"
            rows.append(dict(idx=base + len(rows), id=d["id"], turn=j, n_reason=len(rid), token_ids=rid + aid, tokens=rp + ap_, question=q, src=s))
        with open(os.path.join(OUT, f"token_traces_{s}.jsonl"), "w") as fo:
            for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(s, "squares", len(rows), "trajectories skipped (no reasoning in first 10 turns)", skipped,
              "tokens", sum(len(r["token_ids"]) for r in rows), "reasoning", sum(r["n_reason"] for r in rows), flush=True)
