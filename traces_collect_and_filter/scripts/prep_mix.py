#!/usr/bin/env python3
"""Every assistant turn of agentic_mix.jsonl in token_traces format, for tag_all.py --check, split into part files so
several GPUs can pull them as blocks: OUT/part_NNNN.jsonl with ROWS mix rows each. idx = row number in the mix file
(0-based line), turn = index of the message in row["messages"], token_ids = reasoning ids + answer ids, n_reason.
Same rendering as the kimi-grid mix squares: answer = content + each tool call as
'<tool_call>{"name": ..., "arguments": ...}</tool_call>', joined by newlines. Turns with neither reasoning nor answer
are skipped. Writes OUT/prep_stats.json (per source rows, turns, reasoning and answer tokens).
  python prep_mix.py K2-Horizon-3.7B/tokenizer.json agentic_mix/agentic_mix.jsonl mix_tok
"""
import json, os, sys
from tokenizers import Tokenizer
from prep_agentic import answer
ROWS = 2000
tok = Tokenizer.from_file(sys.argv[1]); MIX, OUT = sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
st = {}


def flush(buf, part):
    items = [(i, j, s, m.get("reasoning_content") or "", answer(m)) for i, s, msgs in buf for j, m in enumerate(msgs) if m["role"] == "assistant"]
    enc = tok.encode_batch([x for *_, r, a in items for x in (r, a)], add_special_tokens=False)
    with open(os.path.join(OUT, f"part_{part:04d}.jsonl.tmp"), "w") as fo:
        for q, (i, j, s, r, a) in enumerate(items):
            ri, ai = enc[2 * q].ids, enc[2 * q + 1].ids
            if ri or ai:
                fo.write(json.dumps(dict(idx=i, turn=j, n_reason=len(ri), token_ids=ri + ai)) + "\n")
                d = st[s]; d["turns"] += 1; d["reason_tok"] += len(ri); d["answer_tok"] += len(ai)
    os.replace(os.path.join(OUT, f"part_{part:04d}.jsonl.tmp"), os.path.join(OUT, f"part_{part:04d}.jsonl"))


buf, part = [], 0
for i, line in enumerate(open(MIX)):
    d = json.loads(line); s = d["source"]
    st.setdefault(s, dict(rows=0, turns=0, reason_tok=0, answer_tok=0))["rows"] += 1
    buf.append((i, s, d["messages"]))
    if len(buf) == ROWS:
        flush(buf, part); buf, part = [], part + 1; print("part", part, flush=True)
if buf:
    flush(buf, part); part += 1
st["total"] = {k: sum(v[k] for v in st.values()) for k in ("rows", "turns", "reason_tok", "answer_tok")}
st["parts"] = part
json.dump(st, open(os.path.join(OUT, "prep_stats.json"), "w"), indent=1)
print(json.dumps(st, indent=1))
