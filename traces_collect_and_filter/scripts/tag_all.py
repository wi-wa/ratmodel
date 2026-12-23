#!/usr/bin/env python3
"""Live tagging of every assistant turn of the Kimi K2.7 traces with the saved kimi-grid probe.

Per assistant turn: sequence = [BOS] + reasoning + [</ifm|think>] + answer (reasoning and answer tokenized alone with
the K2-Horizon tokenizer, no special tokens; same as token_traces.jsonl). K2-Horizon-3.7B is cut after block LAYER
(hidden state = residual stream after that block, = emb_layers/L{LAYER}) and runs in bf16 with no KV cache. The BOS and
</ifm|think> rows are dropped, so token k of the output <-> token k of reasoning + answer.
Probe (labels/probe.npz, W0b format, folded standardization, context k with zero vectors outside the sequence), p =
mean over its seeds. Tag: every token with p > THRESHOLD tags its whole sentence: sentence = tokens after the previous
boundary token up to and including the next one; boundary = token whose text contains . ! ? or a newline; reasoning
and answer are separate (same rule as the kimi-grid page's show prediction).

Output per 64 MB input block: OUT/blocks/<shard>_<start>.npz with per sequence conv_id, turn, n_reason, n_tok, offset
(into the flat arrays) and flat ids (uint32), p (float16), tag (np.packbits of the 0/1 flags, n_total). Blocks are
claimed with lock files, so the run can be restarted and resumes; workers pull blocks dynamically.

  python tag_all.py --gpus 1,2,3,4 --out tagall                       # full run
  python tag_all.py --gpus 6 --out tagcheck --check token_traces.jsonl # the 568 labeled-app traces, for validation
"""
import argparse, glob, json, math, os, queue, sys, threading, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="src")
ap.add_argument("--model", default="K2-Horizon-3.7B")
ap.add_argument("--probe", default="labels/probe.npz")
ap.add_argument("--out", required=True)
ap.add_argument("--gpus", required=True)
ap.add_argument("--layer", type=int, default=12)
ap.add_argument("--threshold", type=float, default=0.8)
ap.add_argument("--tokens-per-batch", type=int, default=65536)
ap.add_argument("--block-mb", type=int, default=64)
ap.add_argument("--check", default=None, help="token_traces.jsonl (or a folder of them, one block per file): tag these sequences instead of the shards")
ap.add_argument("--max-blocks", type=int, default=0, help="stop each worker after this many blocks (benchmark)")
ap.add_argument("--fp32", action="store_true", help="run the model in fp32 (validation only)")
ARGS = ap.parse_args()
THINK_END = 250030
PUNCT = ".!?\n"


def blocks():
    """(name, path, start, end) byte ranges of the shards, or one pseudo-block for --check."""
    if ARGS.check:
        if os.path.isdir(ARGS.check):                                # folder of part files: one block per file
            return [(os.path.basename(f).rsplit(".", 1)[0], f, 0, 0) for f in sorted(glob.glob(os.path.join(ARGS.check, "*.jsonl")))]
        return [("check", ARGS.check, 0, 0)]
    out = []
    for f in sorted(glob.glob(os.path.join(ARGS.src, "*.jsonl"))):
        size, step = os.path.getsize(f), ARGS.block_mb << 20
        sh = os.path.basename(f).split(".")[-2]                      # shard0of4
        out += [(f"{sh}_{s:012d}", f, s, min(s + step, size) - 1) for s in range(0, size, step)]
    return out


def read_block(tok, b):
    """List of (conv_id, turn, reasoning ids, answer ids) for one block."""
    name, path, start, end = b
    if ARGS.check:
        seqs = []
        for line in open(path):
            t = json.loads(line); nr = t["n_reason"]
            seqs.append((t["idx"], t["turn"], t["token_ids"][:nr], t["token_ids"][nr:]))
        return seqs
    items, texts = [], []
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1); f.readline()                          # first line starting at or after start
        while f.tell() <= end:
            line = f.readline()
            if not line:
                break
            d = json.loads(line)
            for j, m in enumerate(d["conversations"]):
                if m["role"] == "assistant":
                    items.append((d["id"], j)); texts += [m.get("reasoning_content") or "", m.get("content") or ""]
    enc = tok.encode_batch(texts, add_special_tokens=False)
    return [(cid, j, enc[2 * i].ids, enc[2 * i + 1].ids) for i, (cid, j) in enumerate(items)
            if enc[2 * i].ids or enc[2 * i + 1].ids]


def worker(rank, dev_index, bos_table):
    import torch, torch.nn.functional as F
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    todo = claim_fn(blocks())
    dev = torch.device(f"cuda:{dev_index}"); torch.cuda.set_device(dev)
    tok = Tokenizer.from_file(os.path.join(ARGS.model, "tokenizer.json"))
    dt = torch.float32 if ARGS.fp32 else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(ARGS.model, trust_remote_code=True, dtype=dt)
    base = model.model
    base.layers = torch.nn.ModuleList(list(base.layers)[:ARGS.layer]); base.config.num_hidden_layers = ARGS.layer
    base.norm = torch.nn.Identity()                                  # residual stream after block LAYER
    del model.lm_head
    base = base.to(dev).eval()
    bos = model.config.bos_token_id
    nparam = sum(p.numel() for n, p in base.named_parameters() if "embed" not in n)
    cfg = base.config; attn_dim = cfg.num_attention_heads * cfg.head_dim

    pz = np.load(ARGS.probe)
    assert "W0b" in pz.files, "probe must be the W0b format"
    W2 = torch.tensor(pz["W2"], device=dev); S, h, OD = W2.shape; D = cfg.hidden_size; O = OD // D; k = (O - 1) // 2
    W2r = W2.view(S, h, O, D).permute(0, 3, 2, 1).reshape(S, D, O * h)     # Y = X @ W2r[s]: block o = W2[s, :, o]
    P = {n: torch.tensor(pz[n], device=dev, dtype=torch.float32) for n in ("b2", "W0b", "b0b", "Wlb", "blb", "Wla", "bla", "w", "b1")}
    B = torch.tensor(bos_table, device=dev)                          # token id -> is sentence boundary

    def probe_p(X, pos, nlen):
        """X (T, D) fp32 rows of all sequences of a batch; pos = position in its sequence; nlen = its length."""
        ps = []
        for s in range(S):
            Y = X @ W2r[s]                                           # (T, O*h)
            A = P["b2"][s].expand(len(X), h).clone()
            for o in range(O):
                sh = o - k
                if sh == 0:
                    A += Y[:, o * h:(o + 1) * h]; continue
                src = torch.zeros_like(A)
                if sh > 0:
                    src[:-sh] = Y[sh:, o * h:(o + 1) * h]
                else:
                    src[-sh:] = Y[:sh, o * h:(o + 1) * h]
                ok = ((pos + sh >= 0) & (pos + sh < nlen)).unsqueeze(1)
                A += src * ok
            x = F.gelu(A, approximate="tanh") @ P["W0b"][s].T + P["b0b"][s]
            for l in range(P["Wlb"].shape[1]):
                x = x + F.gelu(x @ P["Wlb"][s, l].T + P["blb"][s, l], approximate="tanh") @ P["Wla"][s, l].T + P["bla"][s, l]
            ps.append(torch.sigmoid(x @ P["w"][s] + P["b1"][s][0]))
        return torch.stack(ps).mean(0)

    pre = queue.Queue(maxsize=2)                                     # next blocks, tokenized in a background thread

    def producer():
        while True:
            b = todo()
            if b is None:
                pre.put(None); return
            t0 = time.time(); seqs = read_block(tok, b); pre.put((b, seqs, time.time() - t0))
    threading.Thread(target=producer, daemon=True).start()
    nb = 0
    while True:
        item = pre.get()
        if item is None:
            break
        b, seqs, t_tok = item
        name = b[0]; t0 = time.time()
        order = sorted(range(len(seqs)), key=lambda i: -(len(seqs[i][2]) + len(seqs[i][3])))
        res = {}; flops = 0.0; real = 0
        i = 0
        with torch.inference_mode():
            while i < len(order):
                L0 = len(seqs[order[i]][2]) + len(seqs[order[i]][3]) + 2
                nbat = max(1, ARGS.tokens_per_batch // L0)
                bat = order[i:i + nbat]; i += nbat
                ins = []
                for q in bat:
                    _, _, r, a = seqs[q]
                    ins.append([bos] + r + ([THINK_END] + a if a else []))
                Lm = max(map(len, ins))
                ids = torch.zeros((len(ins), Lm), dtype=torch.long)
                for j, s in enumerate(ins):
                    ids[j, :len(s)] = torch.tensor(s)
                H = base(input_ids=ids.to(dev, non_blocking=True), use_cache=False).last_hidden_state   # (b, Lm, D)
                # keep rows 1..nr and nr+2.. of each sequence (drop BOS and </ifm|think>)
                keep_b, keep_t, pos_l, len_l, tok_l = [], [], [], [], []
                for j, q in enumerate(bat):
                    _, _, r, a = seqs[q]; nr, n = len(r), len(r) + len(a)
                    rows = list(range(1, nr + 1)) + list(range(nr + 2, nr + 2 + len(a)))
                    keep_b += [j] * n; keep_t += rows; pos_l.append(torch.arange(n)); len_l.append(torch.full((n,), n)); tok_l += r + a
                    flops += 2 * nparam * len(ins[j]) + 2 * 2 * attn_dim * len(ins[j]) ** 2 / 2 * ARGS.layer; real += len(ins[j])
                X = H[torch.tensor(keep_b, device=dev), torch.tensor(keep_t, device=dev)].float()
                pos = torch.cat(pos_l).to(dev); nlen = torch.cat(len_l).to(dev)
                p = probe_p(X, pos, nlen)
                toks = torch.tensor(tok_l, device=dev)
                brk = B[toks].clone()
                starts = (pos == 0).nonzero().squeeze(1)
                ends = torch.cat([starts[1:], torch.tensor([len(pos)], device=dev)]) - 1
                brk[ends] = True                                     # sequences never share a sentence
                nrs = torch.tensor([len(seqs[q][2]) for q in bat], device=dev); nn_ = torch.tensor([len(seqs[q][2]) + len(seqs[q][3]) for q in bat], device=dev)
                mid = (nrs > 0) & (nrs < nn_)
                brk[(starts + nrs - 1)[mid]] = True                  # reasoning and answer never share a sentence
                bi = brk.long(); seg = torch.cumsum(bi, 0) - bi        # sentence id: boundary token ends its sentence
                seed = (p > ARGS.threshold).float()
                hit = torch.zeros(int(seg[-1]) + 1, device=dev).scatter_reduce(0, seg, seed, "amax")
                tag = hit[seg] > 0
                p_c, tag_c = p.half().cpu().numpy(), tag.cpu().numpy()
                o = 0
                for j, q in enumerate(bat):
                    n = len(seqs[q][2]) + len(seqs[q][3])
                    res[q] = (p_c[o:o + n], tag_c[o:o + n]); o += n
        torch.cuda.synchronize(dev); dt_gpu = time.time() - t0
        # write in original order
        cid = np.array([s[0] for s in seqs], np.int64); turn = np.array([s[1] for s in seqs], np.int16)
        nr = np.array([len(s[2]) for s in seqs], np.int32); nt = np.array([len(s[2]) + len(s[3]) for s in seqs], np.int32)
        off = np.concatenate([[0], np.cumsum(nt)[:-1]]).astype(np.int64)
        ids_flat = np.fromiter((t for s in seqs for t in (s[2] + s[3])), dtype=np.uint32, count=int(nt.sum()))
        p_flat = np.concatenate([res[q][0] for q in range(len(seqs))]); tag_flat = np.concatenate([res[q][1] for q in range(len(seqs))])
        tmp = os.path.join(ARGS.out, "blocks", name + ".tmp.npz")
        np.savez(tmp, conv_id=cid, turn=turn, n_reason=nr, n_tok=nt, offset=off, ids=ids_flat, p=p_flat,
                 tag=np.packbits(tag_flat), n_total=np.int64(len(tag_flat)))
        os.replace(tmp, os.path.join(ARGS.out, "blocks", name + ".npz"))
        mfu = flops / dt_gpu / 312e12
        print(f"{time.strftime('%H:%M:%S')} gpu{dev_index} {name}: {len(seqs)} seqs {int(nt.sum()):,} tok in {dt_gpu:.0f}s "
              f"({int(nt.sum()) / dt_gpu:,.0f} tok/s, MFU {mfu:.0%}, tokenize {t_tok:.0f}s) tagged {tag_flat.mean():.1%}", flush=True)
        nb += 1
        if ARGS.max_blocks and nb >= ARGS.max_blocks:
            break


def claim_fn(all_blocks):
    def todo():
        for b in all_blocks:
            done = os.path.join(ARGS.out, "blocks", b[0] + ".npz"); lock = os.path.join(ARGS.out, "locks", b[0])
            if os.path.exists(done):
                continue
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL)); return b
            except FileExistsError:
                continue
        return None
    return todo


def boundary_table():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(ARGS.model, "tokenizer.json"))
    V = tok.get_vocab_size()
    return np.array([any(c in tok.decode([i], skip_special_tokens=False) for c in PUNCT) for i in range(V)], bool)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    os.makedirs(os.path.join(ARGS.out, "blocks"), exist_ok=True); os.makedirs(os.path.join(ARGS.out, "locks"), exist_ok=True)
    for f in glob.glob(os.path.join(ARGS.out, "locks", "*")):          # locks of an earlier, stopped run
        os.remove(f)
    bt = boundary_table()
    allb = blocks()
    json.dump(dict(vars(ARGS), n_blocks=len(allb), started=time.strftime("%F %T")), open(os.path.join(ARGS.out, "run.json"), "w"), indent=1)
    print("blocks", len(allb), "done", sum(os.path.exists(os.path.join(ARGS.out, "blocks", b[0] + ".npz")) for b in allb),
          "boundary tokens", int(bt.sum()), "of", len(bt), flush=True)
    gpus = [int(g) for g in ARGS.gpus.split(",")]
    os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpus
    os.environ.setdefault("RAYON_NUM_THREADS", "16")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=worker, args=(r, r, bt)) for r in range(len(gpus))]
    for p in ps: p.start()
    for p in ps: p.join()
    n_done = sum(os.path.exists(os.path.join(ARGS.out, "blocks", b[0] + ".npz")) for b in allb)
    print("finished:", n_done, "of", len(allb), "blocks", flush=True)
