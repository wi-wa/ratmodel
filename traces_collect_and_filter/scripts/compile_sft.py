#!/usr/bin/env python3
"""agentic_cleaned_traces_sft.jsonl = agentic_mix_cleaned (5 public sources, cleaned) + agentic_traces_cleaned (the
noguardrails Qwen 4 35B-A3B web-agent episodes, cleaned), one schema, shuffled (seed 0).
Row: {source, id, messages, tools, n_tokens, meta}. Mix rows are kept as they are except n_tokens, which is recounted
after cleaning. Qwen episodes: source "qwen_agentic", id = episode_id, messages without the system message (the mix has
none either), tools, meta = JSON string of the other episode fields (task, level, model, final_answer, end_reason, ...;
"turns"/"tool_events" left out). n_tokens = same count as build_agentic_mix.py (tools JSON + every message's role,
reasoning, content, tool-call names and arguments, joined by newlines, K2-Horizon tokenizer).
  python compile_sft.py agentic_mix_cleaned/agentic_mix_cleaned.jsonl agentic_traces_cleaned/agentic_traces_cleaned.jsonl OUT_DIR
"""
import json, os, random, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file("K2-Horizon-3.7B/tokenizer.json")
MIX, QW, OUT = sys.argv[1:4]


def text(msgs, tools):
    parts = [json.dumps(tools, ensure_ascii=False)] if tools else []
    for m in msgs:
        parts += [m["role"], m.get("reasoning_content") or "", m.get("content") or ""]
        for c in m.get("tool_calls") or []:
            parts += [c["function"]["name"] or "", c["function"]["arguments"] or ""]
    return "\n".join(parts)


def add(batch):                                                    # count in parallel batches
    enc = tok.encode_batch([text(d["messages"], d.get("tools")) for d in batch], add_special_tokens=False)
    for d, e in zip(batch, enc):
        d["n_tokens"] = len(e.ids); rows.append(json.dumps(d, ensure_ascii=False))
        s = st.setdefault(d["source"], dict(rows=0, tokens=0)); s["rows"] += 1; s["tokens"] += d["n_tokens"]
    batch.clear()


rows = []; st = {}; batch = []
for line in open(MIX):
    batch.append(json.loads(line))
    if len(batch) == 2000: add(batch)
add(batch); nsys = 0
for line in open(QW):
    e = json.loads(line); msgs = [m for m in e["messages"] if m["role"] not in ("system", "developer")]; nsys += len(e["messages"]) - len(msgs)
    meta = {k: v for k, v in e.items() if k not in ("messages", "tools", "turns", "tool_events", "system_prompt")}
    batch.append(dict(source="qwen_agentic", id=e["episode_id"], messages=msgs, tools=e.get("tools"), n_tokens=0,
                      meta=json.dumps(meta, ensure_ascii=False)))
    if len(batch) == 2000: add(batch)
add(batch)
random.Random(0).shuffle(rows)
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "agentic_cleaned_traces_sft.jsonl.tmp"), "w") as fo:
    for r in rows: fo.write(r + "\n")
os.replace(os.path.join(OUT, "agentic_cleaned_traces_sft.jsonl.tmp"), os.path.join(OUT, "agentic_cleaned_traces_sft.jsonl"))
st["total"] = dict(rows=len(rows), tokens=sum(v["tokens"] for v in st.values()))
st["qwen_system_msgs_removed"] = nsys
json.dump(st, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
print(json.dumps(st, indent=1))
