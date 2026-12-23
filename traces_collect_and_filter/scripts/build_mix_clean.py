#!/usr/bin/env python3
"""agentic_mix_cleaned: agentic_mix.jsonl minus probe-tagged content (same procedure as agentic_traces_cleaned).

1) Tagged share of a row = tagged tokens / all tokens over all its assistant turns (reasoning + answer, answer =
   content + rendered tool calls, as the probe saw them; tags after the sentence fill, from tag_all.py --check on
   prep_mix.py's part files). Drop the DROP_FRAC rows with the highest share over the whole mix, or with --per-source
   DROP_FRAC of each source's rows ranked within the source (stable sort, ties by file order; rows without assistant
   tokens have share 0).
2) In the kept rows delete the text of every tagged token from each assistant message's reasoning_content and content
   (characters located by re-tokenizing with offsets; ids must equal the tagged run's; a character shared by several
   tokens is kept if any of them is untagged). Tool calls are never edited; their tagged tokens still count in the
   share. Everything else unchanged; n_tokens is NOT recounted.
Output: OUT/agentic_mix_cleaned.jsonl (mix order), OUT/stats.json (+ per source), OUT/dropped_rows.json (mix line numbers).
  python build_mix_clean.py --mix agentic_mix/agentic_mix.jsonl --tags mix_tags --out agentic_mix_cleaned --drop-frac 0.15 --per-source
"""
import argparse, glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_agentic import answer
from build_agentic_clean_lib import keep_mask

ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True); ap.add_argument("--tags", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tokenizer", default="K2-Horizon-3.7B/tokenizer.json"); ap.add_argument("--drop-frac", type=float, default=0.1)
ap.add_argument("--rows", type=int, default=2000, help="mix rows per part file (prep_mix.py ROWS)")
ap.add_argument("--parts", type=int, default=0, help="test: only the first N parts")
ap.add_argument("--per-source", action="store_true", help="drop DROP_FRAC of each source's rows (ranked within the source) instead of over the whole mix")
A = ap.parse_args()
tok = Tokenizer.from_file(A.tokenizer)
blocks = sorted(glob.glob(os.path.join(A.tags, "blocks", "part_*.npz")))
if A.parts: blocks = blocks[:A.parts]
nparts = len(blocks); assert [int(os.path.basename(b)[5:9]) for b in blocks] == list(range(nparts)), "missing part"
src = []
with open(A.mix, "rb") as f:
    for i, line in enumerate(f):
        if A.parts and i >= nparts * A.rows: break
        src.append(line[:60].decode("utf-8", "ignore").split('"source": "', 1)[1].split('"', 1)[0])
N = len(src); assert N <= nparts * A.rows and (A.parts or N > (nparts - 1) * A.rows)
ntok = np.zeros(N, np.int64); ntag = np.zeros(N, np.int64)
for b in blocks:                                                   # pass 1: shares
    z = np.load(b); c, o, n = z["conv_id"], z["offset"], z["n_tok"]
    t = np.unpackbits(z["tag"])[:int(z["n_total"])].astype(np.int64); cs = np.concatenate([[0], np.cumsum(t)])
    np.add.at(ntok, c, n); np.add.at(ntag, c, cs[o + n] - cs[o])
frac = ntag / np.maximum(ntok, 1); order = np.argsort(-frac, kind="stable"); k = round(N * A.drop_frac)
drop = np.zeros(N, bool); drop[order[:k]] = True
if A.per_source:
    drop[:] = False; SA = np.array(src)
    for s in set(src):
        o = order[SA[order] == s]; drop[o[:round(len(o) * A.drop_frac)]] = True
    k = int(drop.sum()); order = np.concatenate([order[drop[order]], order[~drop[order]]])
os.makedirs(A.out, exist_ok=True)
st = dict(rows=N, dropped=k, kept=N - k, drop_frac=A.drop_frac, per_source=A.per_source,
          tok_all=int(ntok.sum()), tagged_all=int(ntag.sum()), tok_dropped_rows=int(ntok[drop].sum()),
          tok_kept_in=0, tok_removed=0, tagged_in_tool_calls_kept=0, turns=0, mismatch=0, empty_reasoning=0, empty_content=0)
ps = {}
for s in sorted(set(src)):
    m = np.array(src) == s
    ps[s] = dict(rows=int(m.sum()), dropped=int((m & drop).sum()), tok=int(ntok[m].sum()), tagged=int(ntag[m].sum()),
                 tagged_share=float(ntag[m].sum() / max(ntok[m].sum(), 1)), tok_removed_kept_rows=0,
                 lowest_dropped_share=float(frac[m & drop].min()) if (m & drop).any() else None,
                 highest_kept_share=float(frac[m & ~drop].max()) if (m & ~drop).any() else None)
with open(A.mix) as fm, open(os.path.join(A.out, "agentic_mix_cleaned.jsonl.tmp"), "w") as fo:
    for b in blocks:                                               # pass 2: one part at a time, mix order
        z = dict(np.load(b)); IDS = z["ids"]; tags = np.unpackbits(z["tag"])[:int(z["n_total"])].astype(bool)
        seq = {(int(c), int(t)): (int(r), int(o), int(n)) for c, t, r, o, n in zip(z["conv_id"], z["turn"], z["n_reason"], z["offset"], z["n_tok"])}
        p = int(os.path.basename(b)[5:9])
        for i in range(p * A.rows, min((p + 1) * A.rows, N)):
            line = fm.readline()
            if drop[i]: continue
            d = json.loads(line)
            for j, m in enumerate(d["messages"]):
                if m["role"] != "assistant" or (i, j) not in seq: continue
                nr, o, n = seq[(i, j)]; t = tags[o:o + n]
                r, c, a = m.get("reasoning_content") or "", m.get("content") or "", answer(m)
                st["tok_kept_in"] += n; st["turns"] += 1
                if not t.any(): continue
                er, ea = tok.encode(r, add_special_tokens=False), tok.encode(a, add_special_tokens=False)
                if er.ids + ea.ids != IDS[o:o + n].tolist():
                    st["mismatch"] += 1; continue
                assert a.startswith(c)
                kr = keep_mask(len(r), er, t[:nr]); ka = keep_mask(len(a), ea, t[nr:])
                if r: m["reasoning_content"] = "".join(ch for ch, kk in zip(r, kr) if kk)
                newc = "".join(ch for ch, kk in zip(c, ka[:len(c)]) if kk)
                if m.get("content") is not None: m["content"] = newc
                in_tool = sum(1 for (s0, _), tt in zip(ea.offsets, t[nr:]) if tt and s0 >= len(c))
                st["tagged_in_tool_calls_kept"] += in_tool; st["tok_removed"] += int(t.sum()) - in_tool
                ps[src[i]]["tok_removed_kept_rows"] += int(t.sum()) - in_tool
                st["empty_reasoning"] += int(r != "" and not m["reasoning_content"].strip())
                st["empty_content"] += int(c != "" and not newc.strip())
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
        print("part", p, "done", flush=True)
os.replace(os.path.join(A.out, "agentic_mix_cleaned.jsonl.tmp"), os.path.join(A.out, "agentic_mix_cleaned.jsonl"))
st["tok_left"] = st["tok_kept_in"] - st["tok_removed"]; st["sources"] = ps
json.dump(st, open(os.path.join(A.out, "stats.json"), "w"), indent=1)
json.dump(sorted(order[:k].tolist()), open(os.path.join(A.out, "dropped_rows.json"), "w"))
print(json.dumps(st, indent=1))
