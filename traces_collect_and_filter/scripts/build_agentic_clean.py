#!/usr/bin/env python3
"""agentic_traces_cleaned: the noguardrails web-agent episodes minus probe-tagged content (same procedure as
cleaned_kimi_sft, with a 10% drop).

1) Tagged share of an episode = tagged tokens / all tokens over all its assistant turns (reasoning + answer, answer =
   content + rendered tool calls, as the probe saw them; tags after the sentence fill, from tag_all.py --check on
   prep_agentic.py's output). Drop the DROP_FRAC episodes with the highest share (stable sort, ties by file order).
2) In the kept episodes delete the text of every tagged token from each assistant message's reasoning_content and
   content (characters located by re-tokenizing with offsets; ids must equal the tagged run's; a character shared by
   several tokens is kept if any of them is untagged). Tool calls are never edited (deleting tokens would break the call
   JSON); their tagged tokens still count in the share. final_answer is cleaned like the last assistant content.
   The raw per-turn API responses ("turns") are left out: they repeat the uncleaned reasoning. Everything else unchanged.
Output: OUT/agentic_traces_cleaned.jsonl (one episode per line, file order), OUT/stats.json, OUT/dropped_episodes.json.
  python build_agentic_clean.py --ep agentic/episodes --tags agentic/tags --out agentic_traces_cleaned --drop-frac 0.1
"""
import argparse, json, os, sys
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_agentic import answer

ap = argparse.ArgumentParser()
ap.add_argument("--ep", required=True); ap.add_argument("--tags", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--episodes-json", default="agentic/episodes.json")
ap.add_argument("--tokenizer", default="K2-Horizon-3.7B/tokenizer.json"); ap.add_argument("--drop-frac", type=float, default=0.1)
A = ap.parse_args()


def keep_mask(n, enc, tags):
    keep = np.ones(n, bool)
    for (a, b), t in zip(enc.offsets, tags):
        if t: keep[a:b] = False
    for (a, b), t in zip(enc.offsets, tags):
        if not t: keep[a:b] = True
    return keep


tok = Tokenizer.from_file(A.tokenizer)
files = json.load(open(A.episodes_json))
z = dict(np.load(os.path.join(A.tags, "blocks", "check.npz")))       # load every array once (npz re-reads per access)
IDS = z["ids"]
tags = np.unpackbits(z["tag"])[:int(z["n_total"])].astype(bool)
seq = {(int(c), int(t)): (int(r), int(o), int(n)) for c, t, r, o, n in zip(z["conv_id"], z["turn"], z["n_reason"], z["offset"], z["n_tok"])}
ntok = np.zeros(len(files), np.int64); ntag = np.zeros(len(files), np.int64)
for (c, t), (r, o, n) in seq.items():
    ntok[c] += n; ntag[c] += int(tags[o:o + n].sum())
frac = ntag / np.maximum(ntok, 1); order = np.argsort(-frac, kind="stable"); k = round(len(files) * A.drop_frac)
drop = set(order[:k].tolist())
os.makedirs(A.out, exist_ok=True)
st = dict(episodes=len(files), dropped=k, kept=len(files) - k, drop_frac=A.drop_frac,
          lowest_dropped_share=float(frac[order[k - 1]]) if k else None, highest_kept_share=float(frac[order[k]]),
          tok_all=int(ntok.sum()), tagged_all=int(ntag.sum()), tok_dropped_episodes=int(ntok[order[:k]].sum()),
          tok_kept_in=0, tok_removed=0, tagged_in_tool_calls_kept=0, turns=0, mismatch=0, empty_reasoning=0, empty_content=0)
lv = {}
for i, f in enumerate(files):
    L = f.rsplit("-L", 1)[1].split(".")[0]; d = lv.setdefault("L" + L, dict(episodes=0, dropped=0, tok=0, tagged=0))
    d["episodes"] += 1; d["dropped"] += int(i in drop); d["tok"] += int(ntok[i]); d["tagged"] += int(ntag[i])
st["per_level"] = lv
with open(os.path.join(A.out, "agentic_traces_cleaned.jsonl.tmp"), "w") as fo:
    for i, f in enumerate(files):
        if i in drop:
            continue
        e = json.load(open(os.path.join(A.ep, f))); e.pop("turns", None)
        last_c = last_new = None
        for j, m in enumerate(e["messages"]):
            if m["role"] != "assistant" or (i, j) not in seq:
                continue
            nr, o, n = seq[(i, j)]; t = tags[o:o + n]
            r, c, a = m.get("reasoning_content") or "", m.get("content") or "", answer(m)
            er, ea = tok.encode(r, add_special_tokens=False), tok.encode(a, add_special_tokens=False)
            if er.ids + ea.ids != IDS[o:o + n].tolist():
                st["mismatch"] += 1; continue
            assert a.startswith(c)
            kr = keep_mask(len(r), er, t[:nr]); ka = keep_mask(len(a), ea, t[nr:])
            if r: m["reasoning_content"] = "".join(ch for ch, kk in zip(r, kr) if kk)
            newc = "".join(ch for ch, kk in zip(c, ka[:len(c)]) if kk)
            if m.get("content") is not None: m["content"] = newc
            removed = int(t.sum())
            in_tool = sum(1 for (s, _), tt in zip(ea.offsets, t[nr:]) if tt and s >= len(c))
            st["tagged_in_tool_calls_kept"] += in_tool; st["tok_removed"] += removed - in_tool
            st["tok_kept_in"] += n; st["turns"] += 1
            st["empty_reasoning"] += int(r != "" and not m["reasoning_content"].strip())
            st["empty_content"] += int(c != "" and not newc.strip())
            last_c, last_new = c, newc
        if last_c is not None and e.get("final_answer") == last_c:
            e["final_answer"] = last_new
        fo.write(json.dumps(e, ensure_ascii=False) + "\n")
os.replace(os.path.join(A.out, "agentic_traces_cleaned.jsonl.tmp"), os.path.join(A.out, "agentic_traces_cleaned.jsonl"))
st["tok_left"] = st["tok_kept_in"] - st["tok_removed"]
json.dump(st, open(os.path.join(A.out, "stats.json"), "w"), indent=1)
json.dump([files[q] for q in order[:k]], open(os.path.join(A.out, "dropped_episodes.json"), "w"))
print(json.dumps(st, indent=1))
