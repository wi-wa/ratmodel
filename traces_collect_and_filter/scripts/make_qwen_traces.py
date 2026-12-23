# 256 agent turns (4 random turns with non-empty reasoning per episode, topped up to 256 at random; seed 0) from the noguardrails web-agent pilot
# episodes (Qwen 4 35B-A3B), in token_traces format: idx (1000+), id = episode id, turn, n_reason, token_ids, tokens
# (reasoning + answer pieces), question (display: level, turn, task prompt), src = "qwen".
# answer = message content + each tool call as '<tool_call>{"name": ..., "arguments": ...}</tool_call>' (own line).
# usage: make_qwen_traces.py tokenizer.json episodes_dir out.jsonl
import glob, json, os, random, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]); EP, OUT = sys.argv[2], sys.argv[3]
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
rng = random.Random(0); idx = 1000; rows = []; pick, rest = [], []
eps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(EP, "*.json")))]
for t in eps:
    ok = [tr for tr in t["turns"] if (tr["response"]["choices"][0]["message"].get("reasoning") or "").strip()]
    s = rng.sample(ok, min(4, len(ok))); pick += [(t, tr) for tr in s]; rest += [(t, tr) for tr in ok if tr not in s]
pick += rng.sample(rest, max(0, 256 - len(pick)))                    # top up to 256 from episodes with more turns
pick.sort(key=lambda x: (x[0]["episode_id"], x[1]["turn"]))
for t, tr in pick:
    if True:
        m = tr["response"]["choices"][0]["message"]
        rid, rp = pieces(m["reasoning"]); aid, apc = pieces(answer(m))
        q = f"L{t['level']} ({t['level_name']}) · turn {tr['turn']} of {t['n_turns']} — {t['task_prompt']}"
        rows.append(dict(idx=idx, id=t["episode_id"], turn=tr["turn"], n_reason=len(rid), token_ids=rid + aid, tokens=rp + apc,
                         question=q, src="qwen", level=t["level"], task_id=t["task_id"]))
        idx += 1
with open(OUT, "w") as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("turns", len(rows), "tokens", sum(len(r["token_ids"]) for r in rows), "reasoning", sum(r["n_reason"] for r in rows),
      "with tool call", sum("<tool_call>" in "".join(r["tokens"][r["n_reason"]:]) for r in rows))
