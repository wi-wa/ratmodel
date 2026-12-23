#!/usr/bin/env python3
"""Every assistant turn of the noguardrails web-agent episodes (EP/<task>-L<level>.json) in token_traces format, for
tag_all.py --check: idx = episode number (sorted file order), turn = index of the message in episode["messages"],
token_ids = reasoning ids + answer ids, n_reason. Same rendering as the kimi-grid Qwen squares (make_qwen_traces.py):
answer = content + each tool call as '<tool_call>{"name": ..., "arguments": ...}</tool_call>', joined by newlines.
Turns with neither reasoning nor answer are skipped. Also writes episodes.json (idx -> file name).
  python prep_agentic.py K2-Horizon-3.7B/tokenizer.json agentic/episodes agentic/agentic_tok.jsonl
"""
import glob, json, os, sys
from tokenizers import Tokenizer


def answer(m):
    parts = [m.get("content") or ""]
    for c in m.get("tool_calls") or []:
        f = c["function"]
        try: args = json.loads(f["arguments"])
        except Exception: args = f["arguments"]
        parts.append("<tool_call>" + json.dumps({"name": f["name"], "arguments": args}, ensure_ascii=False) + "</tool_call>")
    return "\n".join(p for p in parts if p)


if __name__ == "__main__":
    tok = Tokenizer.from_file(sys.argv[1]); EP, OUT = sys.argv[2], sys.argv[3]
    files = sorted(glob.glob(os.path.join(EP, "*.json"))); n = 0; nt = 0
    with open(OUT, "w") as fo:
        for i, f in enumerate(files):
            msgs = json.load(open(f))["messages"]; items = []
            for j, m in enumerate(msgs):
                if m["role"] == "assistant":
                    items.append((j, m.get("reasoning_content") or "", answer(m)))
            enc = tok.encode_batch([x for _, r, a in items for x in (r, a)], add_special_tokens=False)
            for q, (j, r, a) in enumerate(items):
                ri, ai = enc[2 * q].ids, enc[2 * q + 1].ids
                if ri or ai:
                    fo.write(json.dumps(dict(idx=i, turn=j, n_reason=len(ri), token_ids=ri + ai)) + "\n"); n += 1; nt += len(ri) + len(ai)
    json.dump([os.path.basename(f) for f in files], open(os.path.join(os.path.dirname(OUT), "episodes.json"), "w"))
    print("episodes", len(files), "turns", n, "tokens", nt)
