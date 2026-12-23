#!/usr/bin/env python3
"""cleaned_kimi_sft: the Kimi K2.7 SFT conversations minus probe-tagged content.

1) Drop the DROP_FRAC of conversations with the highest tagged share (tagged reasoning+answer tokens / all reasoning+answer
   tokens, all turns; tagall/conv_tagfrac.npz, stable sort, ties by conv id).
2) In the kept conversations delete the text of every tagged token (tags after the sentence fill, tagall/blocks) from each
   assistant turn's reasoning_content and content. Characters are located by re-tokenizing with offsets; the token ids
   must equal the tagged run's. A character shared by several tokens is kept if any of them is untagged.
User turns and all other fields are unchanged. Output: OUT/cleaned_kimi_sft.shard{i}of4.jsonl (source order), stats.json.

  python build_clean.py --src src --tags tagall --out cleaned_kimi_sft --drop-frac 0.4
"""
import argparse, glob, json, os, sys, time
import numpy as np
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="src"); ap.add_argument("--tags", default="tagall"); ap.add_argument("--out", required=True)
ap.add_argument("--tokenizer", default="K2-Horizon-3.7B/tokenizer.json"); ap.add_argument("--drop-frac", type=float, default=0.4)
ap.add_argument("--block-mb", type=int, default=64); ap.add_argument("--procs", type=int, default=48)
ARGS = ap.parse_args()
G = {}


def init():
    from tokenizers import Tokenizer
    G["tok"] = Tokenizer.from_file(ARGS.tokenizer)
    G["drop"] = set(np.load(os.path.join(ARGS.out, "dropped_conv_ids.npy")).tolist())


def clean(text, enc, tags):
    keep = np.ones(len(text), bool)
    for (a, b), t in zip(enc.offsets, tags):
        if t: keep[a:b] = False
    for (a, b), t in zip(enc.offsets, tags):
        if not t: keep[a:b] = True
    return "".join(c for c, k in zip(text, keep) if k)


def work(b):
    name, path, start, end = b
    tok, drop = G["tok"], G["drop"]
    z = np.load(os.path.join(ARGS.tags, "blocks", name + ".npz"))
    tags = np.unpackbits(z["tag"])[:int(z["n_total"])].astype(bool)
    seq = {(int(c), int(t)): (int(r), int(o), int(n)) for c, t, r, o, n in zip(z["conv_id"], z["turn"], z["n_reason"], z["offset"], z["n_tok"])}
    st = dict(convs=0, kept=0, turns=0, tok_in=0, tok_removed=0, empty_reasoning=0, empty_answer=0, mismatch=0)
    lines = []
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1); f.readline()
        while f.tell() <= end:
            line = f.readline()
            if not line:
                break
            d = json.loads(line); st["convs"] += 1
            if d["id"] in drop:
                continue
            st["kept"] += 1
            for j, m in enumerate(d["conversations"]):
                if m["role"] != "assistant" or (d["id"], j) not in seq:
                    continue
                nr, o, n = seq[(d["id"], j)]; t = tags[o:o + n]; ids = z["ids"][o:o + n]
                r, a = m.get("reasoning_content") or "", m.get("content") or ""
                er, ea = tok.encode(r, add_special_tokens=False), tok.encode(a, add_special_tokens=False)
                if er.ids + ea.ids != ids.tolist():
                    st["mismatch"] += 1; continue                # never expected; such a turn is left unchanged
                m["reasoning_content"] = clean(r, er, t[:nr]); m["content"] = clean(a, ea, t[nr:])
                st["turns"] += 1; st["tok_in"] += n; st["tok_removed"] += int(t.sum())
                st["empty_reasoning"] += int(r != "" and not m["reasoning_content"].strip())
                st["empty_answer"] += int(a != "" and not m["content"].strip())
            lines.append(json.dumps(d, ensure_ascii=False))
    part = os.path.join(ARGS.out, "parts", name + ".jsonl")
    with open(part + ".tmp", "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    os.replace(part + ".tmp", part)
    return name, st


if __name__ == "__main__":
    os.makedirs(os.path.join(ARGS.out, "parts"), exist_ok=True)
    c = np.load(os.path.join(ARGS.tags, "conv_tagfrac.npz"))
    frac = c["tagged"] / c["tokens"]; o = np.argsort(-frac, kind="stable"); k = round(len(o) * ARGS.drop_frac)
    np.save(os.path.join(ARGS.out, "dropped_conv_ids.npy"), np.sort(c["conv_id"][o[:k]]))
    cut = float(frac[o[k]])
    print(f"dropping {k:,} of {len(o):,} conversations (tagged share >= {frac[o[k - 1]]:.4f}; highest kept {cut:.4f})", flush=True)
    bl = []
    for f in sorted(glob.glob(os.path.join(ARGS.src, "*.jsonl"))):
        size, step = os.path.getsize(f), ARGS.block_mb << 20; sh = os.path.basename(f).split(".")[-2]
        bl += [(f"{sh}_{s:012d}", f, s, min(s + step, size) - 1) for s in range(0, size, step)]
    tot = {}
    with Pool(ARGS.procs, initializer=init) as pool:
        for i, (name, st) in enumerate(pool.imap_unordered(work, bl)):
            for kk, v in st.items(): tot[kk] = tot.get(kk, 0) + v
            if i % 20 == 0: print(i + 1, "/", len(bl), "blocks", flush=True)
    for sh in sorted({b[0].split("_")[0] for b in bl}):                     # concatenate parts in source order
        with open(os.path.join(ARGS.out, f"cleaned_kimi_sft.{sh}.jsonl"), "w") as fo:
            for b in bl:
                if b[0].startswith(sh + "_"):
                    fo.write(open(os.path.join(ARGS.out, "parts", b[0] + ".jsonl")).read())
    tot.update(drop_frac=ARGS.drop_frac, dropped=k, highest_kept_tagged_share=cut, tok_left=tot["tok_in"] - tot["tok_removed"])
    json.dump(tot, open(os.path.join(ARGS.out, "stats.json"), "w"), indent=1)
    print("done", json.dumps(tot), flush=True)
