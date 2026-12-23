#!/usr/bin/env python3
"""Shrink the kimi-grid to layer-12 embeddings and the squares worth keeping: every square with labels or a label-log
entry, plus the first KEEP unmarked squares of each source in grid order. Writes emb12/<src>/L12.npy + index.json
(chunked from the memory-mapped old files), token_traces*.jsonl filtered (old ones kept as *.pre_compact), and the
page's viz/tokens.json. Usage: compact_grid.py [KEEP=16]"""
import json, os, sys
import numpy as np
KEEP = int(sys.argv[1]) if len(sys.argv) > 1 else 16
L = json.load(open("labels/labels.json"))
marked = {int(k) for k, v in L["labels"].items() if v} | {int(k) for k, v in L.get("neg", {}).items() if v}
for line in open("labels/labels.log.jsonl"):
    try: marked.add(int(json.loads(line)["idx"]))
    except Exception: pass
tok_old = json.load(open("viz/tokens.json")); order = [t[0] for t in tok_old]
new_tok = []
for src, old_dir, tt in (("kimi", "emb_layers", "token_traces.jsonl"), ("qwen", "emb_layers_qwen", "token_traces_qwen.jsonl")):
    idx = {int(k): v for k, v in json.load(open(os.path.join(old_dir, "index.json"))).items()}
    um = [i for i in order if i in idx and i not in marked][:KEEP]
    keep = [i for i in order if i in idx and (i in marked or i in um)]
    n = sum(idx[i][1] for i in keep)
    src_mm = np.load(os.path.join(old_dir, "L12.npy"), mmap_mode="r")
    os.makedirs(f"emb12/{src}", exist_ok=True)
    out = np.lib.format.open_memmap(f"emb12/{src}/L12.npy.tmp.npy", mode="w+", dtype=src_mm.dtype, shape=(n, src_mm.shape[1]))
    ni, r = {}, 0
    for i in keep:
        o, c = idx[i]; out[r:r + c] = src_mm[o:o + c]; ni[str(i)] = [r, c]; r += c
    out.flush(); del out
    os.replace(f"emb12/{src}/L12.npy.tmp.npy", f"emb12/{src}/L12.npy")
    json.dump(ni, open(f"emb12/{src}/index.json", "w"))
    ks = set(keep); lines = open(tt).readlines()
    if not os.path.exists(tt + ".pre_compact"): open(tt + ".pre_compact", "w").writelines(lines)
    open(tt, "w").writelines(l for l in lines if json.loads(l)["idx"] in ks)
    new_tok += [t for t in tok_old if t[0] in ks]
    print(src, "kept", len(keep), "(marked", len(ks - set(um)), "+ unmarked", len(um), ") deleted", len(idx) - len(keep), "rows", n)
json.dump(new_tok, open("viz/tokens.json.tmp", "w"), ensure_ascii=False, separators=(",", ":")); os.replace("viz/tokens.json.tmp", "viz/tokens.json")
print("tokens.json entries", len(new_tok))
