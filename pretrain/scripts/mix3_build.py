# HISTORICAL (marked 24 Dec 2026): this script built mix_v3_tok32k / mix_v3_t8192 (and the quick-test slices mix_v3s*) for the first run (7 Dec 2026) on birget. Its inputs
# (kimi_traces' cleaned Kimi traces, ratsynth's articles and raw_data on birget) are no longer kept: birget is retired. The
# corpus mix_v3_t8192 stays on Olivia. The canonical pipeline is scripts/run23/build.py (from the Hugging Face dataset).
"""mix_v3: a pretraining corpus of the cleaned Kimi K2.7 traces, ratsynth's synthgen articles (7 Dec 2026, the user via
master/claude) and the source documents the articles were written from (ratsynth's raw_data, 31 sources; the user), with mix_v2's tokenizer (32,768 ids), rows of 4,096, in mix_v2's corpus format, built on birget.

  mix3_build.py kimi       the cleaned Kimi conversations (kimi_traces' cleaned_kimi_sft, 4 shards) in mwdf's chat template
                           with the reasoning of every assistant turn shown:
                             <bos><user>q<end_of_turn>\\n think <assistant><think>r</think>\\n a<end_of_turn>[\\n<user>...]<eos>
                           (an assistant turn whose reasoning is empty: \\n<assistant>a<end_of_turn>). Left out: conversations
                           whose user turns share a 13-word sequence with the GSM8K test set or MATH-500 (as in sft_prep.py).
  mix3_build.py articles   the articles (field "text"): <bos>text<eos>. Left out: those whose source text ("user_input") shares a
                           13-word sequence with mix_v2's held-out LessWrong / Scott documents (as in sft_prep_lw.py).
  mix3_build.py raw        every document of ratsynth's raw_data/*.jsonl (31 sources: LessWrong, Alignment Forum, Scott
                           Alexander, ...), once, formatted as in sft_prep_lw.py: title, body, then "Comments" and the
                           comments depth-first ("Comment:" / "Reply:"), as <bos>text<eos>. Left out: those that share a
                           13-word sequence with mix_v2's held-out LessWrong / Scott documents.
  mix3_build.py merge      held out: Kimi conversations (about HELD tokens; training conversations with the same first user
                           message are left out) and articles (one article of each of randomly drawn source documents, about
                           HELD tokens; all other articles of those source documents, and the source documents themselves (raw), are left out
                           of training). Every
                           document longer than a row (4,097 tokens) is cut into consecutive blocks of 4,096 inputs and one
                           target (block k = tokens[4096k : 4096k + 4097], so neighbouring blocks share one token and every
                           target is scored once, as src/packing.py would cut it). All documents and blocks are shuffled
                           (seed 0) and written as one train_tokens.bin (uint16) with train_offsets.npy and train_sources.npy
                           (0 articles, 1 kimi, 2 raw). Held-out sets: val_kimi, val_articles, and mix_v2's (val_tokens.bin = web
                           rows, lesswrong, scott, traces). The headline loss weighs articles, kimi and raw by their share of
                           the training tokens; raw's held-out sets are mix_v2's LessWrong and Scott (raw's share split between
                           them as raw's Scott Alexander sources to the rest); web and traces weight 0. stats.json, SHA256SUMS.

  mix3_build.py merge --frac F --T T --out DIR   a test corpus (7 Dec 2026, the quick tests of weight decay, context,
                           MTP and loops): the same held-out documents, a random fraction F of the training documents
                           (seed 1, drawn before cutting, so corpora of different T hold the same documents) cut for rows of
                           T. Its first held-out set (val_tokens.bin + val_offsets.npy, documents) is val_articles; mix_v2's
                           web rows become val_web (each row a document), so every set fits any T.

Every step can be run again: what is finished is kept.
"""
import argparse, base64, collections, glob, hashlib, json, os, re, shutil, time
from multiprocessing import Pool
import numpy as np
from local_values import expand   # placeholders in the defaults ($PROJECT, ...): scripts/local.env

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["kimi", "articles", "raw", "merge"])
ap.add_argument("--raw", default="$BIRGET_ROOT/synthgen/raw_data")
ap.add_argument("--kimi", default="$BIRGET_ROOT/traces/cleaned_kimi_sft")
ap.add_argument("--articles", default="$BIRGET_ROOT/synthgen/outputs/corpus/pretrain.jsonl")
ap.add_argument("--articles_sha256", default=None, help="the expected sha256 of the articles file (checked before reading)")
ap.add_argument("--v2", default="$BIRGET_ROOT/train/data/mix_v2_tok32k")
ap.add_argument("--work", default="$BIRGET_ROOT/train/data/mix_v3_work")
ap.add_argument("--out", default="$BIRGET_ROOT/train/data/mix_v3_tok32k")
ap.add_argument("--workers", type=int, default=96)
ap.add_argument("--chunk_mb", type=int, default=64)
ap.add_argument("--held", type=int, default=1_000_000, help="tokens of each new held-out set (about)")
ap.add_argument("--frac", type=float, default=1.0, help="merge: keep this fraction of the training documents (a test corpus)")
ap.add_argument("--T", type=int, default=4096, help="merge: the row length the corpus is cut for")
args = ap.parse_args()
for _k, _v in vars(args).items():
    if isinstance(_v, str):
        setattr(args, _k, expand(_v))

T = args.T
ROW = T + 1
SEED = 0
SOURCES = ("articles", "kimi", "raw")
SCOTT = ("scott_acx", "scott_ssc", "scott_lesswrong", "scott_squid314")
spec = json.load(open(os.path.join(args.v2, "tokenizer.json")))
SPECIAL = dict(spec["special"])
BOS, EOS = spec["bos"], spec["eos"]
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


ENC = None


def get_enc():
    global ENC
    if ENC is None:
        import tiktoken
        ENC = tiktoken.Encoding(name="corpus", pat_str=spec["pattern"],
                                mergeable_ranks={base64.b64decode(t): r for r, t in enumerate(spec["tokens"])},
                                special_tokens={**SPECIAL, "<|endoftext|>": EOS}, explicit_n_vocab=len(spec["tokens"]) + len(SPECIAL) + 1)
    return ENC


def enc(s):
    return get_enc().encode_ordinary(s) if s else []


GRAM = re.compile(r"[a-z0-9]+")
gram_key = lambda g: hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest()


def grams(text, n=13):
    w = GRAM.findall(text.lower())
    return {gram_key(w[i:i + n]) for i in range(len(w) - n + 1)}


SELF = re.compile(r"\b(kimi|moonshot)\b|\bI(?:'m| am) (?:ChatGPT|Claude|Qwen|Gemini|GPT-?\d|Llama|DeepSeek)\b", re.I)
WS = re.compile(r"\s+")
qhash = lambda q: int.from_bytes(hashlib.sha1(WS.sub(" ", q).strip().lower().encode()).digest()[:8], "little")
G = set()                       # the 13-word sequences a step checks against (set in the parent before the pool forks)


def chunks(path):
    size, step = os.path.getsize(path), args.chunk_mb << 20
    return [(path, a, min(a + step, size)) for a in range(0, size, step)]


def lines(path, a, b):
    with open(path, "rb") as f:
        if a:
            f.seek(a - 1)
            if f.read(1) != b"\n":
                f.readline()                    # the line that straddles a belongs to the previous chunk
        while f.tell() < b:
            line = f.readline()
            if not line.endswith(b"\n"):
                if line.strip():
                    raise ValueError(f"{path}: an unfinished last line")
                break
            yield line


def done_json(file, st):
    json.dump(st, open(file + ".tmp", "w"), indent=1)
    os.replace(file + ".tmp", file)


# ---------------------------------------------------------------------------------------------------------------- kimi
def render(conv):
    """mwdf's chat template (scripts/sft_prep.py's render), every assistant turn with its reasoning shown if it has any."""
    sp = SPECIAL
    ids = [BOS]
    st = collections.Counter()
    for i, m in enumerate(conv):
        role, content = m["role"], m.get("content") or ""
        reason = (m.get("reasoning_content") or "") if role == "assistant" else ""
        think = role == "assistant" and reason.strip() != ""
        if role not in ("user", "assistant"):
            raise ValueError(f"role {role!r}")
        if i:
            ids += enc("\n think " if think else "\n")
        elif think:
            ids += enc(" think ")
        if role == "user":
            ids += [sp["<user>"]] + enc(content) + [sp["<end_of_turn>"]]
        else:
            st["assistant turns"] += 1
            if think:
                ids += [sp["<assistant>"], sp["<think>"]] + enc(reason) + [sp["</think>"]] + enc("\n " + content) + [sp["<end_of_turn>"]]
            else:
                st["assistant turns without reasoning"] += 1
                ids += [sp["<assistant>"]] + enc(content) + [sp["<end_of_turn>"]]
            if not content.strip():
                st["assistant turns with an empty answer"] += 1
    return ids + [EOS], st


def kimi_work(job):
    path, a, b = job
    k = f"{os.path.basename(path).split('.')[1]}_{a // (args.chunk_mb << 20):04d}"
    out = os.path.join(args.work, "kimi", k)
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    toks, lens, ids, q1 = [], [], [], []
    st = collections.Counter()
    for line in lines(path, a, b):
        r = json.loads(line)
        c = r["conversations"]
        st["read"] += 1
        users = [m.get("content") or "" for m in c if m["role"] == "user"]
        if any(grams(u) & G for u in users):
            st["left out: GSM8K / MATH-500 overlap"] += 1
            continue
        if any(SELF.search((m.get("content") or "") + " " + (m.get("reasoning_content") or "")) for m in c if m["role"] == "assistant"):
            st["kept, names itself / Kimi / Moonshot"] += 1
        seq, s2 = render(c)
        st.update(s2)
        toks.append(np.asarray(seq, "<u2")); lens.append(len(seq)); ids.append(r["id"]); q1.append(qhash(users[0] if users else ""))
    arr = np.concatenate(toks) if toks else np.zeros(0, "<u2")
    arr.tofile(out + ".tok")
    np.save(out + ".len.npy", np.asarray(lens, np.int64)); np.save(out + ".id.npy", np.asarray(ids, np.int64))
    np.save(out + ".q.npy", np.asarray(q1, np.uint64))
    st = dict(st, kept=len(lens), tokens=int(arr.size))
    done_json(out + ".json", st)
    return st


def eval_grams():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    gsm = pq.read_table(os.path.join(os.path.dirname(args.v2), "gsm8k", "test.parquet")).column("question").to_pylist()
    m500 = [json.loads(l)["problem"] for l in open(hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset"))]
    g = set()
    for q in gsm + m500:
        g |= grams(q)
    return len(gsm), len(m500), g


def step_kimi():
    os.makedirs(os.path.join(args.work, "kimi"), exist_ok=True)
    ng, nm, g = eval_grams()
    G.update(g)
    say(f"GSM8K test {ng} questions, MATH-500 {nm} problems: {len(G)} 13-word sequences")
    shards = sorted(glob.glob(os.path.join(args.kimi, "cleaned_kimi_sft.shard*of4.jsonl")))
    assert len(shards) == 4, shards
    jobs = [j for p in shards for j in chunks(p)]
    tot = collections.Counter()
    with Pool(args.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(kimi_work, jobs)):
            tot.update(st)
            if i % 20 == 0:
                say(f"kimi {i + 1}/{len(jobs)} chunks: {tot['kept']} conversations, {tot['tokens'] / 1e9:.3f}B tokens")
    tot = dict(tot, gsm8k_questions=ng, math500_problems=nm, chunks=len(jobs))
    done_json(os.path.join(args.work, "kimi.json"), tot)
    say("kimi done: " + json.dumps(tot))


# ------------------------------------------------------------------------------------------------------------ articles
def art_work(job):
    path, a, b = job
    out = os.path.join(args.work, "articles", f"{a // (args.chunk_mb << 20):05d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    toks, lens, rec, src, mod = [], [], [], [], []
    st = collections.Counter()
    for line in lines(path, a, b):
        r = json.loads(line)
        st["read"] += 1
        text = r.get("text") or ""
        if not text.strip():
            st["left out: empty text"] += 1
            continue
        if grams(r.get("user_input") or "") & G:
            st["left out: source overlaps mix_v2's held-out LessWrong / Scott"] += 1
            continue
        seq = [BOS] + enc(text) + [EOS]
        toks.append(np.asarray(seq, "<u2")); lens.append(len(seq))
        rec.append(str(r.get("record_id"))); src.append(str(r.get("source"))); mod.append(str(r.get("model")))
    arr = np.concatenate(toks) if toks else np.zeros(0, "<u2")
    arr.tofile(out + ".tok")
    np.save(out + ".len.npy", np.asarray(lens, np.int64))
    json.dump(dict(record=rec, source=src, model=mod), open(out + ".meta.json", "w"))
    st = dict(st, kept=len(lens), tokens=int(arr.size))
    done_json(out + ".json", st)
    return st


def held_grams():
    n = 0
    for name in ("lesswrong", "scott"):
        tk = np.fromfile(os.path.join(args.v2, f"val_{name}_tokens.bin"), dtype="<u2")
        off = np.load(os.path.join(args.v2, f"val_{name}_offsets.npy"))
        for a, b in zip(off[:-1], off[1:]):
            ids = [int(i) for i in tk[a:b] if i < EOS and i not in SPECIAL.values()]
            G.update(grams(get_enc().decode(ids))); n += 1
    say(f"mix_v2's held-out LessWrong + Scott: {n} documents, {len(G)} 13-word sequences")
    return n


def step_articles():
    if args.articles_sha256:
        h = hashlib.sha256()
        with open(args.articles, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        assert h.hexdigest() == args.articles_sha256, f"sha256 {h.hexdigest()} is not the expected one"
        say("articles file sha256 checked")
    os.makedirs(os.path.join(args.work, "articles"), exist_ok=True)
    n = held_grams()
    jobs = chunks(args.articles)
    tot = collections.Counter()
    with Pool(args.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(art_work, jobs)):
            tot.update(st)
            if i % 20 == 0:
                say(f"articles {i + 1}/{len(jobs)} chunks: {tot['kept']} articles, {tot['tokens'] / 1e9:.3f}B tokens")
    tot = dict(tot, file=args.articles, bytes=os.path.getsize(args.articles), sha256=args.articles_sha256, chunks=len(jobs),
               held_out_documents=n)
    done_json(os.path.join(args.work, "articles.json"), tot)
    say("articles done: " + json.dumps(tot))


# ----------------------------------------------------------------------------------------------------------------- raw
def fmt_raw(r):
    """sft_prep_lw.py's format: title, body, then the comments depth-first (a reply after its parent)."""
    parts = [r.get("title") or "", r.get("body") or ""]
    cs = [c for c in (r.get("comments") or []) if (c.get("body") or "").strip() and not c.get("deleted")]
    kids = collections.defaultdict(list)
    ids = {c.get("id") for c in cs}
    for c in cs:
        kids[c.get("parent_id") if c.get("parent_id") in ids else None].append(c)
    order, stack = [], [(c, 0) for c in reversed(kids.get(None, []))]
    while stack:                                # depth first, children in their order (no recursion limit)
        c, d = stack.pop()
        order.append((c, d))
        stack += [(k, d + 1) for k in reversed(kids.get(c.get("id"), []))]
    if order:
        parts.append("Comments")
        parts += [("Comment:\n" if d == 0 else "Reply:\n") + c["body"].strip() for c, d in order]
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def raw_work(job):
    path, a, b = job
    src_name = os.path.basename(path)[:-6]
    out = os.path.join(args.work, "raw", f"{src_name}_{a // (args.chunk_mb << 20):04d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    toks, lens, rec = [], [], []
    st = collections.Counter()
    for line in lines(path, a, b):
        r = json.loads(line)
        st["read"] += 1
        text = fmt_raw(r)
        if not text:
            st["left out: empty"] += 1
            continue
        if grams(text) & G:
            st["left out: overlaps mix_v2's held-out LessWrong / Scott"] += 1
            continue
        seq = [BOS] + enc(text) + [EOS]
        toks.append(np.asarray(seq, "<u2")); lens.append(len(seq)); rec.append(str(r.get("id")))
    arr = np.concatenate(toks) if toks else np.zeros(0, "<u2")
    arr.tofile(out + ".tok")
    np.save(out + ".len.npy", np.asarray(lens, np.int64))
    json.dump(dict(record=rec, source=[src_name] * len(rec)), open(out + ".meta.json", "w"))
    st = dict(st, kept=len(lens), tokens=int(arr.size))
    done_json(out + ".json", st)
    return dict(st, source=src_name)


def step_raw():
    os.makedirs(os.path.join(args.work, "raw"), exist_ok=True)
    n = held_grams()
    files = sorted(glob.glob(os.path.join(args.raw, "*.jsonl")))
    assert len(files) == 31, len(files)
    jobs = [j for f in files for j in chunks(f)]
    tot, per = collections.Counter(), collections.Counter()
    with Pool(args.workers) as pool:
        for st in pool.imap_unordered(raw_work, jobs):
            src_name = st.pop("source", None)
            tot.update({k: v for k, v in st.items()})
            if src_name:
                per[src_name] += st["tokens"]
    tot = dict(tot, files=len(files), chunks=len(jobs), held_out_documents=n)
    done_json(os.path.join(args.work, "raw.json"), tot)
    say("raw done: " + json.dumps(tot))


# --------------------------------------------------------------------------------------------------------------- merge
def load_parts(kind):
    files = sorted(glob.glob(os.path.join(args.work, kind, "*.json")))
    files = [f for f in files if not f.endswith(".meta.json")]
    arrs, lens, extra = [], [], collections.defaultdict(list)
    for f in files:
        b = f[:-5]
        arrs.append(np.fromfile(b + ".tok", dtype="<u2")); lens.append(np.load(b + ".len.npy"))
        if kind == "kimi":
            extra["id"].append(np.load(b + ".id.npy")); extra["q"].append(np.load(b + ".q.npy"))
        else:
            m = json.load(open(b + ".meta.json"))
            for k in m:
                extra[k] += m[k]
    arr, ln = np.concatenate(arrs), np.concatenate(lens)
    ex = {k: (np.concatenate(v) if kind == "kimi" else v) for k, v in extra.items()}
    return arr, ln, ex


def blocks(lens):
    """(document index, start within it, length) of every block: documents of at most ROW tokens whole, longer ones
    cut into blocks of up to ROW tokens that start every T tokens (neighbours share one token)."""
    n = np.maximum(1, (lens - 1 + T - 1) // T)
    doc = np.repeat(np.arange(len(lens)), n)
    k = np.arange(len(doc)) - np.repeat(np.cumsum(n) - n, n)
    start = k * T
    length = np.minimum(ROW, lens[doc] - start)
    return doc, start, length


def doc_hashes(arr, starts, lens):
    return {hashlib.blake2b(arr[a:a + n].tobytes(), digest_size=12).digest() for a, n in zip(starts.tolist(), lens.tolist())}


def step_merge():
    rng = np.random.default_rng(SEED)
    nb = np.array([len(base64.b64decode(t)) for t in spec["tokens"]] + [0] * (len(SPECIAL) + 1), np.int64)
    ka, kl, kx = load_parts("kimi")
    aa, al, ax = load_parts("articles")
    ra, rl, rx = load_parts("raw")
    ks, as_, rs = np.cumsum(kl) - kl, np.cumsum(al) - al, np.cumsum(rl) - rl
    say(f"kimi {len(kl)} conversations {ka.size / 1e9:.3f}B tokens; articles {len(al)} {aa.size / 1e9:.3f}B tokens")
    assert len(np.unique(kx["id"])) == len(kx["id"]), "a Kimi conversation twice"

    # ---- held out: Kimi conversations, and those with the same first user message out of training
    order = rng.permutation(len(kl))
    take = order[:int(np.searchsorted(np.cumsum(kl[order]), args.held)) + 1]
    k_held = np.zeros(len(kl), bool); k_held[take] = True
    k_same = np.isin(kx["q"], kx["q"][k_held]) & ~k_held
    # ---- held out: one article of each of randomly drawn source documents; their other articles out of training
    rec = np.array(ax["record"])
    urec, rinv = np.unique(rec, return_inverse=True)
    a_held, a_drop, have = np.zeros(len(al), bool), np.zeros(len(al), bool), 0
    by_rec = collections.defaultdict(list)
    for i, r in enumerate(rinv.tolist()):
        by_rec[r].append(i)
    for r in rng.permutation(len(urec)).tolist():
        if have >= args.held:
            break
        i = int(rng.choice(by_rec[r]))
        a_held[i] = True; have += int(al[i])
        a_drop[by_rec[r]] = True
    a_drop &= ~a_held
    held_src = {(ax["source"][i], ax["record"][i]) for i in np.nonzero(a_held)[0].tolist()}
    r_drop = np.array([(s_, r_) in held_src for s_, r_ in zip(rx["source"], rx["record"])], bool)
    say(f"raw {len(rl)} documents {ra.size / 1e9:.3f}B tokens; {int(r_drop.sum())} of them are the source documents of "
        f"held-out articles: left out")
    say(f"held out: kimi {int(k_held.sum())} conversations ({int(kl[k_held].sum())} tokens, {int(k_same.sum())} training "
        f"conversations with the same first message left out); articles {int(a_held.sum())} ({have} tokens) from "
        f"{int(a_held.sum())} source documents, their other {int(a_drop.sum())} articles left out")

    # ---- training blocks
    parts = []
    sub = np.random.default_rng(1)                          # a test corpus: a fraction of the training documents
    for si, arr, starts, lens, keep in ((0, aa, as_, al, ~(a_held | a_drop)), (1, ka, ks, kl, ~(k_held | k_same)), (2, ra, rs, rl, ~r_drop)):
        idx = np.nonzero(keep)[0]
        if args.frac < 1:
            idx = np.sort(sub.choice(idx, int(round(len(idx) * args.frac)), replace=False))
        d, s, n = blocks(lens[idx])
        parts.append((si, arr, starts[idx][d] + s, n, lens[idx], d))
    split = {SOURCES[si]: dict(documents_cut=int((ln > ROW).sum()), blocks_from_them=int(np.isin(d, np.nonzero(ln > ROW)[0]).sum()),
                               tokens_in_them=int(ln[ln > ROW].sum()), longest=int(ln.max()))
             for si, arr, st, n, ln, d in parts}
    say("documents longer than a row, cut into blocks: " + json.dumps(split))

    # ---- no held-out document among the training documents (exact token sequences of the first block)
    tr_hash = {si: doc_hashes(arr, st, n) for si, arr, st, n, ln, d in parts}
    held_sets = {}
    for name, si, arr, starts, lens, mask in (("articles", 0, aa, as_, al, a_held), ("kimi", 1, ka, ks, kl, k_held)):
        i = np.nonzero(mask)[0]
        held_sets[name] = (np.concatenate([arr[a:a + n] for a, n in zip(starts[i].tolist(), lens[i].tolist())]), lens[i])
    check = {n: len(doc_hashes(t, np.cumsum(l) - l, np.minimum(l, ROW)) & tr_hash[si]) for (n, (t, l)), si in zip(held_sets.items(), (0, 1))}
    say("held-out documents found among the training blocks: " + json.dumps(check))
    assert not any(check.values())

    # ---- write: all blocks shuffled into one file
    os.makedirs(args.out, exist_ok=True)
    src = np.concatenate([np.full(len(n), si, np.uint8) for si, arr, st, n, ln, d in parts])
    which = np.concatenate([np.full(len(n), j) for j, (si, arr, st, n, ln, d) in enumerate(parts)])
    pos = np.concatenate([st for si, arr, st, n, ln, d in parts])
    length = np.concatenate([n for si, arr, st, n, ln, d in parts])
    perm = rng.permutation(len(src))
    src, which, pos, length = src[perm], which[perm], pos[perm], length[perm]
    counts = {s: dict(documents=0, blocks=0, tokens=0, bytes=0) for s in SOURCES}
    srcs_arr = [p[1] for p in parts]
    with open(os.path.join(args.out, "train_tokens.bin.tmp"), "wb") as fh:
        step = 1 << 20
        for c in range(0, len(perm), step):
            buf = np.concatenate([srcs_arr[w][a:a + n] for w, a, n in zip(which[c:c + step].tolist(), pos[c:c + step].tolist(), length[c:c + step].tolist())])
            buf.tofile(fh)
            for si in range(len(SOURCES)):
                m = src[c:c + step] == si
                counts[SOURCES[si]]["blocks"] += int(m.sum())
    for si, arr, st, n, ln, d in parts:
        c = counts[SOURCES[si]]
        c["documents"] = len(ln); c["tokens"] = int(n.sum()); c["bytes"] = int(sum(int(nb[arr[a:a + k]].sum()) for a, k in zip(st.tolist(), n.tolist())))
    offsets = np.concatenate([[0], np.cumsum(length)]).astype(np.int64)
    os.replace(os.path.join(args.out, "train_tokens.bin.tmp"), os.path.join(args.out, "train_tokens.bin"))
    np.save(os.path.join(args.out, "train_offsets.npy"), offsets)
    np.save(os.path.join(args.out, "train_sources.npy"), src)
    assert offsets[-1] == os.path.getsize(os.path.join(args.out, "train_tokens.bin")) // 2

    # ---- held-out sets: the new ones, and mix_v2's (copied)
    held_info = {}
    test = args.frac < 1 or T != 4096           # a test corpus: the first held-out set is val_articles, as documents
    for name, (t, l) in held_sets.items():
        stem = "val" if (test and name == "articles") else f"val_{name}"
        t.astype("<u2").tofile(os.path.join(args.out, f"{stem}_tokens.bin"))
        np.save(os.path.join(args.out, f"{stem}_offsets.npy"), np.concatenate([[0], np.cumsum(l)]).astype(np.int64))
        held_info[name] = dict(documents=len(l), tokens=int(t.size), bytes=int(nb[t].sum()))
    for f in ("val_lesswrong_tokens.bin", "val_lesswrong_offsets.npy", "val_scott_tokens.bin",
              "val_scott_offsets.npy", "val_traces_tokens.bin", "val_traces_offsets.npy", "tokenizer.json"):
        shutil.copyfile(os.path.join(args.v2, f), os.path.join(args.out, f))
    web = np.fromfile(os.path.join(args.v2, "val_tokens.bin"), dtype="<u2")
    if test:                                    # mix_v2's web rows as documents (one per row of 4,097)
        web.tofile(os.path.join(args.out, "val_web_tokens.bin"))
        np.save(os.path.join(args.out, "val_web_offsets.npy"), np.arange(0, web.size + 1, 4097, dtype=np.int64))
    else:
        web.tofile(os.path.join(args.out, "val_tokens.bin"))
    v2 = json.load(open(os.path.join(args.v2, "stats.json")))
    tt = sum(c["tokens"] for c in counts.values()); tb = sum(c["bytes"] for c in counts.values())
    w = {n: dict(tokens=0.0, bytes=0.0) for n in ("web", "lesswrong", "scott", "traces")}
    w.update({s: dict(tokens=counts[s]["tokens"] / tt, bytes=counts[s]["bytes"] / tb) for s in SOURCES})
    # raw's held-out sets: mix_v2's LessWrong and Scott, raw's share split as its Scott Alexander sources to the rest
    keep = np.nonzero(~r_drop)[0]
    scott_tok = int(sum(int(rl[i]) for i in keep.tolist() if rx["source"][i] in SCOTT))
    f_scott = scott_tok / max(1, int(rl[keep].sum()))
    rw = w.pop("raw")
    w["scott"] = {k: v * f_scott for k, v in rw.items()}
    w["lesswrong"] = {k: v * (1 - f_scott) for k, v in rw.items()}
    sets = ["kimi", "web", "lesswrong", "scott", "traces"] if test else ["lesswrong", "scott", "traces", "articles", "kimi"]
    stats = dict(
        what=(f"a test corpus of mix_v3: {args.frac:.4f} of its training documents, rows of {T}" if test else
              "mix_v3_tok32k: the cleaned Kimi K2.7 traces + ratsynth's synthgen articles + their source documents") + " (scripts/mix3_build.py)",
        rule=__doc__, row_tokens=T, frac=args.frac, vocab=v2["vocab"], special=v2["special"], bos=v2["bos"], eos=v2["eos"],
        train=dict(tokens=tt, documents_and_blocks=len(src), sources=list(SOURCES), **counts, cut=split),
        held_out=dict(**held_info, mix_v2="val_tokens.bin (web rows), val_lesswrong, val_scott, val_traces: copied from mix_v2_tok32k"),
        held_out_sets=sets, held_out_first="articles" if test else "web", held_out_weights=w,
        held_out_rule=f"headline = articles, kimi and raw weighted by their share of the training tokens (bytes for bits per byte); raw's share on mix_v2's lesswrong ({1 - f_scott:.3f}) and scott ({f_scott:.3f}) sets; web and traces weight 0",
        overlap_check=check,
        left_out=dict(kimi_same_first_message=int(k_same.sum()), articles_of_held_out_sources=int(a_drop.sum()),
                      raw_sources_of_held_out_articles=int(r_drop.sum())),
        build=dict(kimi=json.load(open(os.path.join(args.work, "kimi.json"))), articles=json.load(open(os.path.join(args.work, "articles.json"))),
                   raw=json.load(open(os.path.join(args.work, "raw.json"))), seed=SEED))
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    sums = []
    for f in sorted(os.listdir(args.out)):
        if f in ("SHA256SUMS",) or f.endswith(".tmp"):
            continue
        h = hashlib.sha256()
        with open(os.path.join(args.out, f), "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        sums.append(f"{h.hexdigest()}  {f}")
    open(os.path.join(args.out, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
    say("merge done: " + json.dumps(dict(train=stats["train"], held_out=held_info)))


if __name__ == "__main__":
    dict(kimi=step_kimi, articles=step_articles, raw=step_raw, merge=step_merge)[args.step]()
