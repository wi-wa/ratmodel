# Per conversation of the full Kimi set: K2-Horizon token counts per turn -> max/sum of reasoning and answer over
# assistant turns, sum of user tokens. Output npz: id, max_r, max_a, sum_r, sum_a, sum_u, turns.
# usage: turn_lengths.py tokenizer.json src_dir out.npz [procs]
import json, os, sys, numpy as np
from multiprocessing import Pool
from tokenizers import Tokenizer
TOKF, SRC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; PROCS = int(sys.argv[4]) if len(sys.argv) > 4 else 48
tok = None


def work(args):
    path, start, end = args
    global tok
    if tok is None:
        tok = Tokenizer.from_file(TOKF)
    out = []
    with open(path, "rb") as f:
        if start:                                          # skip to the first line that starts at or after `start`
            f.seek(start - 1); f.readline()
        while f.tell() <= end:
            line = f.readline()
            if not line:
                break
            d = json.loads(line); c = d["conversations"]
            texts, kinds = [], []
            for m in c:
                if m["role"] == "assistant":
                    texts += [m.get("reasoning_content") or "", m.get("content") or ""]; kinds += ["r", "a"]
                else:
                    texts.append(m.get("content") or ""); kinds.append("u")
            n = [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]
            r = [x for x, k in zip(n, kinds) if k == "r"] or [0]; a = [x for x, k in zip(n, kinds) if k == "a"] or [0]
            out.append((d["id"], max(r), max(a), sum(r), sum(a), sum(x for x, k in zip(n, kinds) if k == "u"), len(r)))
    return out


if __name__ == "__main__":
    jobs = []
    for f in sorted(os.listdir(SRC)):
        if f.endswith(".jsonl"):
            p = os.path.join(SRC, f); size = os.path.getsize(p); step = 64 << 20
            jobs += [(p, s, min(s + step, size) - 1) for s in range(0, size, step)]
    rows = []
    with Pool(PROCS) as pool:
        for i, out in enumerate(pool.imap_unordered(work, jobs)):
            rows += out
            if i % 20 == 0:
                print(i + 1, "/", len(jobs), "blocks", len(rows), "convs", flush=True)
    a = np.array(rows, dtype=np.int64)
    np.savez(OUT, id=a[:, 0], max_r=a[:, 1], max_a=a[:, 2], sum_r=a[:, 3], sum_a=a[:, 4], sum_u=a[:, 5], turns=a[:, 6])
    print("done", len(a), "convs; unique ids", len(np.unique(a[:, 0])))
