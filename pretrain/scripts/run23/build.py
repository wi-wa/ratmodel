"""The corpora of the December run (23 Dec 2026, plans/run_dec23.md section 2), built on an Olivia CPU node from the
Hugging Face dataset Ambulare/ratmodel (scripts/run23/hf_fetch.sh downloads it), with mix_v3's tokenizer (32,768 ids,
pretrain/tokenizer/tokenizer.json in the repository).

Where the held-out sets of the first run come from (24 Dec 2026; before, from the corpus folders mix_v3_t8192,
cool_v1_t32768, sft_v1_t32768):
  - articles (val_tokens.bin), kimi, web, lesswrong, scott, traces: the Hub's heldout_tokenized/ (--heldout; hf_fetch.sh
    downloads it with data/, hf_files.tsv has their sha256), byte for byte the files of mix_v3_t8192;
  - agentic, agentic_asst: NOT published (3 of their 133 traces hold the client IP address of the machine that ran the
    web-agent episodes; the user: no IP addresses in anything uploaded). They exist only with the corpora on Olivia
    (cool_v1_t32768: val_agentic, sft_v1_t32768: val_agentic_asst, and both in every r23_* corpus): the default, or
    --agentic_heldout <a folder that holds both>.

  build.py ref        the held-out sets of the last run that stay comparable, and what must not leak into training:
                        mix_v3_t8192's val_articles (val_tokens.bin) and val_kimi, cool_v1's val_agentic: hashes of their
                        token sequences (and the Kimi sets' first user messages); mix_v2's held-out LessWrong / Scott
                        documents: their 13-word sequences; GSM8K test and MATH-500: their 13-word sequences
  build.py tok KIND   every document of one source tokenized, in 32 MB chunks (KIND: articles raw code kimi agentic
                      dialogues, or all):
                        articles   <bos>text<eos>
                        raw        <bos>title, body, "Comments", the comments depth-first ("Comment:" / "Reply:")<eos>
                                   (mix_v3's format)
                        code       <bos>text<eos> (finemath-4plus, proof-pile, stack-edu)
                        kimi       mwdf's chat template with every turn's reasoning (mix_v3's render)
                        agentic    the cooldown's chat and tool format (cool_v1's render)
                        dialogues  the chat template, no reasoning
  build.py merge      the three corpora and their held-out sets:
                        main  rows of 8,192: every training document once, train_repeats.npy gives its passes (articles 3,
                              raw 4, code and maths 2, Kimi 2, agentic 2, dialogues 3); train.py spreads every copy over
                              its part of the phase (src/packing.py spread_order)
                        cool  rows of 32,768: articles from high-priority sources (a cap on articles per source, ~2.5B),
                              all raw once, code and maths the top ~0.65B by score (within each of the three sets, in
                              proportion), Kimi ~0.45B, agentic ~1.4B, dialogues (3 passes if the main phase did not have
                              them, else 1)
                        sft   rows of 32,768: successful agentic traces ~1.3B (loss on assistant turns only:
                              train_trained.bin), replay on every token: articles 0.2B, raw 0.15B, code 0.05B, Kimi 0.1B
                      Left out of all three: the held-out raw documents (metadata.held_out) and every article / dialogue
                      written from them (source_id); raw documents sharing a 13-word sequence with mix_v2's held-out
                      LessWrong / Scott and their articles; articles equal to one of mix_v3's held-out articles and all
                      articles / raw of their source documents; Kimi conversations equal to a held-out one, with the same
                      first user message, or sharing a 13-word sequence with GSM8K test / MATH-500 (as mix_v3); agentic
                      traces of cool_v1's held-out rule (blake2b(id) % 1000 == 0).
                      Held-out sets (the same files in all three corpora): articles (first; mix_v3's), kimi (mix_v3's),
                      raw (new: ~1.5M tokens of the held-out raw documents of at most 16,384 tokens), code (new: ~1M tokens), agentic (cool_v1's),
                      agentic_asst (the same traces, assistant tokens only), lesswrong, scott, web, traces (mix_v2's,
                      weight 0). The headline weighs articles, kimi, raw, code and agentic (sft: agentic_asst) by their
                      share of the (trained) training tokens of that corpus.
Every step can be run again: what is finished is kept.
"""
import argparse, base64, collections, glob, hashlib, json, os, re, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/
from local_values import expand   # placeholders in the defaults ($PROJECT, ...): scripts/local.env

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["ref", "tok", "merge", "heldout"])
ap.add_argument("kind", nargs="?", default="all")
ap.add_argument("--hf", default="$WORK/run23/hf/data")
ap.add_argument("--work", default="$WORK/run23/work")
ap.add_argument("--data", default="$PROJECT/pretrain/data")
ap.add_argument("--heldout", default="$WORK/run23/hf/heldout_tokenized", help="the Hub's heldout_tokenized/ (six held-out sets)")
ap.add_argument("--agentic_heldout", default="", help="a folder with val_agentic_* and val_agentic_asst_* (default: "
                "<data>/cool_v1_t32768 and <data>/sft_v1_t32768); these two sets are not published")
ap.add_argument("--name", default="r23", help="merge: the corpora are <data>/<name>_main_t8192, _cool_t32768, _sft_t32768")
ap.add_argument("--only", default="main,cool,sft", help="merge: which corpora")
ap.add_argument("--workers", type=int, default=120)
ap.add_argument("--chunk_mb", type=int, default=32)
ap.add_argument("--no_dialogues_in_main", action="store_true")
args = ap.parse_args()
for _k, _v in vars(args).items():
    if isinstance(_v, str):
        setattr(args, _k, expand(_v))
TOKENIZER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tokenizer", "tokenizer.json")   # pretrain/tokenizer/
spec = json.load(open(TOKENIZER))
PUBLIC_SETS = ["", "kimi", "web", "lesswrong", "scott", "traces"]     # held-out sets on the Hub ('' = articles, val_tokens.bin)
AGENTIC_HELD = {"agentic": os.path.join(args.data, "cool_v1_t32768"), "agentic_asst": os.path.join(args.data, "sft_v1_t32768")}
if args.agentic_heldout:
    AGENTIC_HELD = {k: args.agentic_heldout for k in AGENTIC_HELD}
SP = dict(spec["special"])
BOS, EOS, ASSIST, EOT = spec["bos"], spec["eos"], SP["<assistant>"], SP["<end_of_turn>"]
KINDS = ["articles", "raw", "code", "kimi", "agentic", "dialogues"]
SRC_ID = {k: i for i, k in enumerate(["articles", "kimi", "raw", "agentic", "code", "dialogues"])}   # train_sources.npy
CODE_SETS = ["finemath-4plus", "proof-pile", "stack-edu"]
AGENTIC_SETS = ["nemotron", "openresearcher", "openthoughts", "termgrade", "open_swe", "qwen_agentic"]
PRIO = {"high": 0, "standard": 1, "other": 2}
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
                                special_tokens={**SP, "<|endoftext|>": EOS}, explicit_n_vocab=len(spec["tokens"]) + len(SP) + 1)
    return ENC


def enc(s):
    return get_enc().encode_ordinary(s) if s else []


def dec(ids):
    return get_enc().decode([int(i) for i in ids if int(i) < len(spec["tokens"])])


def h64(s):
    return int.from_bytes(hashlib.blake2b(str(s).encode(), digest_size=8).digest(), "little")


def thash(arr):
    return int.from_bytes(hashlib.blake2b(np.ascontiguousarray(arr, dtype="<u2").tobytes(), digest_size=8).digest(), "little")


GRAM = re.compile(r"[a-z0-9]+")
WS = re.compile(r"\s+")
qhash = lambda q: int.from_bytes(hashlib.sha1(WS.sub(" ", q).strip().lower().encode()).digest()[:8], "little")


def grams(text, n=13):
    w = GRAM.findall(text.lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(len(w) - n + 1)}


def js(o):
    return json.dumps(o, ensure_ascii=False)


def lines(path, a, b):
    with open(path, "rb") as f:
        if a:
            f.seek(a - 1)
            if f.read(1) != b"\n":
                f.readline()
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


def held_folder(name):
    """The folder that holds held-out set `name` ('' = articles); a clear stop when it is not there."""
    if name in PUBLIC_SETS:
        folder = args.heldout
        if not os.path.exists(os.path.join(folder, (f"val_{name}_" if name else "val_") + "tokens.bin")):
            sys.exit(f"held-out set '{name or 'articles'}' not found in {folder}: download the Hub's heldout_tokenized/ "
                     f"(scripts/run23/hf_fetch.sh) or give --heldout")
        return folder
    folder = AGENTIC_HELD[name]
    if not os.path.exists(os.path.join(folder, f"val_{name}_tokens.bin")):
        sys.exit(f"val_{name}_tokens.bin not found in {folder}. The agentic held-out sets (val_agentic, val_agentic_asst) "
                 "are not published: 3 of their 133 traces hold the client IP address of the machine that ran the web-agent "
                 "episodes, and nothing with an IP address is uploaded. They are kept with the corpora on Olivia "
                 "(cool_v1_t32768, sft_v1_t32768, every r23_* corpus): give --agentic_heldout <a folder with both>.")
    return folder


def load_docs(name):
    """(tokens, offsets) of a held-out set; name '' is the first set (val_tokens.bin)."""
    p = os.path.join(held_folder(name), f"val_{name}_" if name else "val_")
    tok = np.fromfile(p + "tokens.bin", dtype="<u2")
    off = np.load(p + "offsets.npy")
    return tok, off


def copy_heldout():
    """The held-out sets of the first run into <work>/heldout/ (from there into every corpus); returns that folder."""
    hv = os.path.join(args.work, "heldout")
    os.makedirs(hv, exist_ok=True)
    for name in PUBLIC_SETS + list(AGENTIC_HELD):
        folder = held_folder(name)
        for suf in ("tokens.bin", "offsets.npy", "trained.bin"):
            f = os.path.join(folder, (f"val_{name}_" if name else "val_") + suf)
            if os.path.exists(f):
                shutil.copy(f, os.path.join(hv, (f"val_{name}_" if name else "val_") + suf))
    return hv


def step_heldout():
    """build.py heldout: only the copy above (merge does it too), with the sha256 of every file, to check the sources."""
    hv = copy_heldout()
    for f in sorted(os.listdir(hv)):
        say(hashlib.sha256(open(os.path.join(hv, f), "rb").read()).hexdigest(), f)


# ------------------------------------------------------------------------------------------------------------- ref
def step_ref():
    os.makedirs(args.work, exist_ok=True)
    ref = {}
    tok, off = load_docs("")
    ref["articles_hash"] = np.array([thash(tok[off[i]:off[i + 1]]) for i in range(len(off) - 1)], np.uint64)
    tok, off = load_docs("kimi")
    ref["kimi_hash"] = np.array([thash(tok[off[i]:off[i + 1]]) for i in range(len(off) - 1)], np.uint64)
    q = []
    for i in range(len(off) - 1):
        d = tok[off[i]:off[i + 1]]
        a = np.nonzero(d == SP["<user>"])[0]
        if len(a):
            b = a[0] + 1 + np.nonzero(d[a[0] + 1:] == EOT)[0][0]
            q.append(qhash(dec(d[a[0] + 1:b])))
    ref["kimi_q"] = np.array(q, np.uint64)
    tok, off = load_docs("agentic")
    ref["agentic_hash"] = np.array([thash(tok[off[i]:off[i + 1]]) for i in range(len(off) - 1)], np.uint64)
    g = set()
    for name in ("lesswrong", "scott"):
        tok, off = load_docs(name)
        for i in range(len(off) - 1):
            g |= grams(dec(tok[off[i]:off[i + 1]]))
    ref["lw_grams"] = np.array(sorted(g), np.uint64)
    import pyarrow.parquet as pq, subprocess
    ev = os.path.join(args.work, "evalsets")
    os.makedirs(ev, exist_ok=True)
    for url, f in (("https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet", "gsm8k_test.parquet"),
                   ("https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl", "math500.jsonl")):
        if not os.path.exists(os.path.join(ev, f)):
            subprocess.run(["curl", "-sSL", "--retry", "5", "-o", os.path.join(ev, f), url], check=True)
    gsm = pq.read_table(os.path.join(ev, "gsm8k_test.parquet")).column("question").to_pylist()
    m500 = [json.loads(l)["problem"] for l in open(os.path.join(ev, "math500.jsonl"))]
    g = set()
    for t in gsm + m500:
        g |= grams(t)
    ref["eval_grams"] = np.array(sorted(g), np.uint64)
    np.savez(os.path.join(args.work, "ref.npz"), **ref)
    say("ref:", {k: len(v) for k, v in ref.items()}, f"gsm8k {len(gsm)}, math500 {len(m500)}")


G_LW = G_EVAL = None


def load_ref():
    global G_LW, G_EVAL
    z = np.load(os.path.join(args.work, "ref.npz"))
    G_LW, G_EVAL = set(z["lw_grams"].tolist()), set(z["eval_grams"].tolist())
    return z


# -------------------------------------------------------------------------------------------------------- renders
def render_chat(conv, st):
    """mwdf's chat template (mix3_build.py's render): every assistant turn with its reasoning if it has any."""
    ids = [BOS]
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
            ids += [SP["<user>"]] + enc(content) + [EOT]
        else:
            st["assistant turns"] += 1
            if think:
                ids += [ASSIST, SP["<think>"]] + enc(reason) + [SP["</think>"]] + enc("\n " + content) + [EOT]
            else:
                st["assistant turns without reasoning"] += 1
                ids += [ASSIST] + enc(content) + [EOT]
    return ids + [EOS]


def render_agentic(r, st):
    """cool_build.py's render: tool definitions first, calls at the end of the assistant turn, results between turns."""
    ids = [BOS]
    first = True
    tools = [t.get("function", t) for t in (r.get("tools") or [])]
    if tools:
        ids += [SP["<tool>"]] + enc(js(tools)) + [SP["</tool>"]]
        first = False
    for m in r["messages"]:
        role, content = m["role"], m.get("content") or ""
        if not isinstance(content, str):
            content = js(content)
        if role == "assistant":
            reason = m.get("reasoning_content") or ""
            think = reason.strip() != ""
            ids += enc(("\n think " if think else "\n") if not first else (" think " if think else ""))
            ids += [ASSIST]
            if think:
                ids += [SP["<think>"]] + enc(reason) + [SP["</think>"]] + enc("\n " + content)
            else:
                ids += enc(content)
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        st["tool calls with arguments that are not JSON"] += 1
                ids += [SP["<tool>"]] + enc(js({"name": f.get("name"), "arguments": a})) + [SP["</tool>"]]
            ids += [EOT]
        elif role == "user":
            ids += enc("" if first else "\n") + [SP["<user>"]] + enc(content) + [EOT]
        elif role == "tool":
            ids += enc("" if first else "\n") + [SP["<tool>"]] + enc(content) + [SP["</tool>"]]
        else:
            raise ValueError(f"role {role!r}")
        first = False
    return ids + [EOS]


def success(r):
    """sft_build.py's ok(): a successful / complete trajectory."""
    s, m = r["source"], r.get("meta") or {}
    if isinstance(m, str):
        m = json.loads(m)
    if s == "open_swe":
        return m.get("resolved") == 1
    if s == "termgrade":
        return m.get("reward") == 1.0 and m.get("status") == "scored"
    if s == "openthoughts":
        return m.get("result") is None
    if s == "qwen_agentic":
        return m.get("end_reason") == "final_answer" and bool(m.get("final_answer"))
    if s == "openresearcher":
        return m.get("status") == "success"
    if s == "nemotron":
        return True
    raise ValueError(f"source {s!r}")


def fmt_raw(r):
    """mix3_build.py's raw format."""
    parts = [r.get("title") or "", r.get("body") or ""]
    cs = [c for c in (r.get("comments") or []) if (c.get("body") or "").strip() and not c.get("deleted")]
    kids = collections.defaultdict(list)
    ids = {c.get("id") for c in cs}
    for c in cs:
        kids[c.get("parent_id") if c.get("parent_id") in ids else None].append(c)
    order, stack = [], [(c, 0) for c in reversed(kids.get(None, []))]
    while stack:
        c, d = stack.pop()
        order.append((c, d))
        stack += [(k, d + 1) for k in reversed(kids.get(c.get("id"), []))]
    if order:
        parts.append("Comments")
        parts += [("Comment:\n" if d == 0 else "Reply:\n") + c["body"].strip() for c, d in order]
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def doc(kind, r, st):
    """(token ids, numeric fields) of one document."""
    if kind == "articles":
        return [BOS] + enc(r["text"]) + [EOS], dict(sid=h64(r["source_id"]), orig=r.get("run") == "original")
    if kind == "raw":
        md = r.get("metadata") or {}
        text = fmt_raw(r)
        return [BOS] + enc(text) + [EOS], dict(rid=h64(r["id"]), held=bool(md.get("held_out")),
                                              prio=PRIO.get(md.get("priority"), 2), lw=bool(grams(text) & G_LW))
    if kind == "code":
        s = r.get("selection_rank") if r["source"] == "proof-pile" else r.get("score")
        ids = [BOS] + enc(r["text"]) + [EOS]
        if len(ids) - 2 != r.get("token_count", len(ids) - 2):
            st["token_count differs"] += 1
        return ids, dict(cid=h64(f"{r['source']}:{r['id']}"), sub=CODE_SETS.index(r["source"]), score=float(s if s is not None else -1e9))
    if kind == "kimi":
        c = r["conversations"]
        users = [m.get("content") or "" for m in c if m["role"] == "user"]
        return render_chat(c, st), dict(q=qhash(users[0] if users else ""), gsm=any(grams(u) & G_EVAL for u in users))
    if kind == "agentic":
        held = h64x(r["id"]) % 1000 == 0
        return render_agentic(r, st), dict(src=AGENTIC_SETS.index(r["source"]), ok=success(r), cheld=held)
    if kind == "dialogues":
        return render_chat(r["messages"], st), dict(sid=h64(r["source_id"]))
    raise ValueError(kind)


def h64x(tid):
    """cool_build.py's held(): blake2b of the trace id."""
    return int.from_bytes(hashlib.blake2b(str(tid).encode(), digest_size=8).digest(), "little")


def files(kind):
    sub = dict(articles="articles", raw="raw_data", code="pretrain_code_and_math/*", kimi="traces/kimi_k2_7",
               agentic="traces/[!k]*", dialogues="dialogues")[kind]
    return sorted(glob.glob(os.path.join(args.hf, sub, "*.jsonl")))


def tok_work(job):
    kind, path, a, b, out = job
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    toks, lens, hs, meta = [], [], [], collections.defaultdict(list)
    st = collections.Counter()
    for line in lines(path, a, b):
        r = json.loads(line)
        ids, m = doc(kind, r, st)
        st["documents"] += 1
        arr = np.asarray(ids, "<u2")
        toks.append(arr); lens.append(len(ids)); hs.append(thash(arr))
        for k, v in m.items():
            meta[k].append(v)
    arr = np.concatenate(toks) if toks else np.zeros(0, "<u2")
    arr.tofile(out + ".tok")
    np.savez(out + ".npz", lens=np.asarray(lens, np.int64), hash=np.asarray(hs, np.uint64),
             **{k: np.asarray(v) for k, v in meta.items()})
    st = dict(st, tokens=int(arr.size))
    done_json(out + ".json", st)
    return st


def step_tok():
    load_ref()
    for kind in (KINDS if args.kind == "all" else args.kind.split(",")):
        fs = files(kind)
        if not fs:
            say(f"{kind}: no files")
            continue
        os.makedirs(os.path.join(args.work, kind), exist_ok=True)
        jobs, stepb = [], args.chunk_mb << 20
        for path in fs:
            size = os.path.getsize(path)
            for a in range(0, size, stepb):
                jobs.append((kind, path, a, min(a + stepb, size), os.path.join(args.work, kind, f"{len(jobs):05d}")))
        say(f"{kind}: {len(fs)} files, {len(jobs)} chunks")
        tot = collections.Counter()
        with Pool(args.workers) as pool:
            for i, st in enumerate(pool.imap_unordered(tok_work, jobs)):
                tot.update(st)
                if (i + 1) % 100 == 0:
                    say(f"  {kind} {i + 1}/{len(jobs)}: {tot['documents']} documents, {tot['tokens'] / 1e9:.3f}B tokens")
        done_json(os.path.join(args.work, kind + ".json"), dict(chunks=len(jobs), **tot))
        say(f"{kind} done: {dict(tot)}")


# ---------------------------------------------------------------------------------------------------------- merge
class Src:
    """All documents of one source: tokens, offsets, hashes and fields, in chunk order."""
    def __init__(self, kind):
        n = json.load(open(os.path.join(args.work, kind + ".json")))["chunks"]
        toks, meta = [], collections.defaultdict(list)
        for k in range(n):
            p = os.path.join(args.work, kind, f"{k:05d}")
            toks.append(np.fromfile(p + ".tok", dtype="<u2"))
            z = np.load(p + ".npz")
            for f in z.files:
                meta[f].append(z[f])
        self.tok = np.concatenate(toks)
        self.m = {f: np.concatenate(v) for f, v in meta.items()}
        self.lens = self.m["lens"]
        self.off = np.concatenate([[0], np.cumsum(self.lens)])
        self.n = len(self.lens)
        assert self.off[-1] == len(self.tok)


def pick_tokens(idx, lens, budget, rng):
    """Documents drawn at random from idx until their tokens reach budget (all of them if they hold less)."""
    idx = idx[rng.permutation(len(idx))]
    c = np.cumsum(lens[idx])
    return np.sort(idx[:int(np.searchsorted(c, budget)) + 1])


def trained_of(tok):
    """sft_build.py's: 1 for the tokens of assistant turns after <assistant> through <end_of_turn>."""
    i = np.arange(len(tok))
    la = np.maximum.accumulate(np.where(tok == ASSIST, i, -1))
    le = np.maximum.accumulate(np.where((tok == EOT) | (tok == BOS), i, -1))
    le = np.concatenate([[-1], le[:-1]])
    return ((la >= 0) & (la < i) & (la > le)).astype(np.uint8)


def write_docs(prefix, parts):
    """parts: [(Src, indices)] -> <prefix>tokens.bin, <prefix>offsets.npy; returns the token array."""
    pieces, lens = [], []
    for s, idx in parts:
        for i in idx:
            pieces.append(s.tok[s.off[i]:s.off[i + 1]])
        lens.append(s.lens[idx])
    tok = np.concatenate(pieces) if pieces else np.zeros(0, "<u2")
    off = np.concatenate([[0], np.cumsum(np.concatenate(lens))]).astype(np.int64)
    tok.tofile(prefix + "tokens.bin")
    np.save(prefix + "offsets.npy", off)
    return tok


def step_merge():
    ref = load_ref()
    rng = np.random.default_rng(23)
    nbytes = np.zeros(32768, np.int64)
    nbytes[:len(spec["tokens"])] = [len(base64.b64decode(t)) for t in spec["tokens"]]
    S = {k: Src(k) for k in KINDS if os.path.exists(os.path.join(args.work, k + ".json"))}
    say("loaded:", {k: (s.n, int(s.off[-1])) for k, s in S.items()})
    A, R, C, K, G = S["articles"], S["raw"], S["code"], S["kimi"], S["agentic"]
    D = S.get("dialogues")
    info = {}
    # --- leaks
    old_art = np.isin(A.m["hash"], ref["articles_hash"])
    drop_src = set(A.m["sid"][old_art].tolist())
    info["articles equal to mix_v3 held-out articles"] = int(old_art.sum())
    info["mix_v3 held-out articles found"] = f"{len(set(A.m['hash'][old_art].tolist()))} of {len(ref['articles_hash'])}"
    raw_held = R.m["held"]
    raw_lw = R.m["lw"] & ~raw_held
    drop_src |= set(R.m["rid"][raw_held | raw_lw].tolist())
    info["raw held out (metadata.held_out)"] = int(raw_held.sum())
    info["raw left out: 13-word overlap with mix_v2 held-out LessWrong / Scott"] = int(raw_lw.sum())
    drop_src_arr = np.array(sorted(drop_src), np.uint64)
    a_drop = np.isin(A.m["sid"], drop_src_arr)
    info["articles left out (from held-out / overlapping / mix_v3-held-out sources)"] = int(a_drop.sum())
    info["articles from held-out raw documents"] = int(np.isin(A.m["sid"], R.m["rid"][raw_held]).sum())
    r_drop = np.isin(R.m["rid"], drop_src_arr)
    k_old = np.isin(K.m["hash"], ref["kimi_hash"])
    k_q = np.isin(K.m["q"], ref["kimi_q"]) & ~k_old
    k_gsm = K.m["gsm"] & ~k_old & ~k_q
    k_drop = k_old | k_q | K.m["gsm"]
    info["kimi equal to mix_v3 held-out"] = int(k_old.sum())
    info["kimi same first user message as a held-out one"] = int(k_q.sum())
    info["kimi GSM8K / MATH-500 overlap"] = int(k_gsm.sum())
    g_held = G.m["cheld"]
    info["agentic held out (cool_v1 rule)"] = int(g_held.sum())
    info["agentic held-out equal to cool_v1's val_agentic"] = int(np.isin(G.m["hash"][g_held], ref["agentic_hash"]).sum())
    info["cool_v1 val_agentic traces"] = len(ref["agentic_hash"])
    c_held = (C.m["cid"] % np.uint64(2000)) == 0
    keep = dict(articles=np.nonzero(~a_drop)[0], raw=np.nonzero(~r_drop)[0], code=np.nonzero(~c_held)[0],
                kimi=np.nonzero(~k_drop)[0], agentic=np.nonzero(~g_held)[0])
    if D is not None:
        d_drop = np.isin(D.m["sid"], drop_src_arr)
        info["dialogues left out (held-out sources)"] = int(d_drop.sum())
        keep["dialogues"] = np.nonzero(~d_drop)[0]
    say(json.dumps(info, indent=1))
    # --- held-out sets: written once, copied into every corpus
    hv = copy_heldout()
    hr = np.nonzero(raw_held & (R.lens <= 16384))[0]          # (a few threads of 100k+ tokens would make most of it)
    hr = pick_tokens(hr, R.lens, 1.5e6, np.random.default_rng(1))
    write_docs(os.path.join(hv, "val_raw_"), [(R, hr)])
    hc = np.nonzero(c_held)[0]
    hc = pick_tokens(hc, C.lens, 1.0e6, np.random.default_rng(2))
    write_docs(os.path.join(hv, "val_code_"), [(C, hc)])
    held_info = dict(raw=dict(documents=len(hr), tokens=int(R.lens[hr].sum())), code=dict(documents=len(hc), tokens=int(C.lens[hc].sum())),
                     copied="articles (val_tokens.bin), kimi, lesswrong, scott, web, traces: the Hub's heldout_tokenized/ (= mix_v3_t8192's); "
                          "agentic: cool_v1_t32768's, agentic_asst: sft_v1_t32768's (not published)")
    SETS = ["kimi", "raw", "code", "agentic", "agentic_asst", "lesswrong", "scott", "web", "traces"]
    say("held out:", held_info)

    def corpus(name, T, plan, sft=False, what=""):
        """plan: [(kind, indices, passes)] -> <data>/<name>."""
        out = os.path.join(args.data, name)
        os.makedirs(out, exist_ok=True)
        parts, reps, srcs, stats = [], [], [], {}
        trained_total = trained_bytes_total = 0
        for kind, idx, passes in plan:
            s = S[kind]
            parts.append((s, idx))
            reps.append(np.full(len(idx), passes, np.uint8)); srcs.append(np.full(len(idx), SRC_ID[kind], np.int8))
            ntok = int(s.lens[idx].sum())
            stats[kind] = dict(documents=len(idx), tokens=ntok, passes=passes, tokens_with_passes=ntok * passes)
        tok = write_docs(os.path.join(out, "train_"), parts)
        off = np.load(os.path.join(out, "train_offsets.npy"))
        np.save(os.path.join(out, "train_sources.npy"), np.concatenate(srcs))
        rep = np.concatenate(reps)
        if (rep != 1).any():
            np.save(os.path.join(out, "train_repeats.npy"), rep)
        elif os.path.exists(os.path.join(out, "train_repeats.npy")):
            os.remove(os.path.join(out, "train_repeats.npy"))
        # trained tokens and bytes per source (sft: assistant turns of agentic, all of the replay)
        pos = 0
        trn = np.ones(len(tok), np.uint8) if sft else None
        for (kind, idx, passes), (s, _) in zip(plan, parts):
            n = int(s.lens[idx].sum())
            seg = tok[pos:pos + n]
            if sft and kind == "agentic":
                trn[pos:pos + n] = trained_of(seg)
            m = trn[pos:pos + n].astype(bool) if sft else slice(None)
            tt = int(m.sum()) if sft else n
            tb = int(np.bincount(seg[m], minlength=32768) @ nbytes)
            stats[kind].update(trained_tokens=tt, trained_bytes=tb)
            trained_total += tt * passes; trained_bytes_total += tb * passes
            pos += n
        if sft:
            trn.tofile(os.path.join(out, "train_trained.bin"))
        for f in os.listdir(hv):
            shutil.copy(os.path.join(hv, f), os.path.join(out, f))
        shutil.copy(TOKENIZER, os.path.join(out, "tokenizer.json"))
        # the headline: sources by their share of the trained tokens (with passes)
        on = {"articles": "articles", "kimi": "kimi", "raw": "raw", "code": "code", "agentic": "agentic_asst" if sft else "agentic",
              "dialogues": "kimi"}
        w = {n: dict(tokens=0.0, bytes=0.0) for n in ["articles"] + SETS}
        for kind, st in stats.items():
            w[on[kind]]["tokens"] += st["trained_tokens"] * st["passes"] / trained_total
            w[on[kind]]["bytes"] += st["trained_bytes"] * st["passes"] / trained_bytes_total
        info2 = dict(what=what, rule=__doc__, row_tokens=T, vocab=32768, special=SP, bos=BOS, eos=EOS,
                     train=dict(tokens=int(off[-1]), tokens_with_passes=int(sum(s["tokens_with_passes"] for s in stats.values())),
                                trained_tokens_with_passes=trained_total, documents=len(off) - 1,
                                sources=[k for k, _ in sorted(SRC_ID.items(), key=lambda kv: kv[1])], **stats),
                     held_out=held_info, held_out_sets=SETS, held_out_first="articles", held_out_weights=w,
                     held_out_rule="headline = articles, kimi (+ dialogues), raw, code and " + ("agentic_asst" if sft else "agentic")
                                   + " weighted by their share of the trained training tokens with passes (bytes for bits per byte); "
                                     "lesswrong, scott, web, traces" + (", agentic" if sft else ", agentic_asst") + " weight 0",
                     left_out=info, source=dict(hf="Ambulare/ratmodel", folder=args.hf))
        done_json(os.path.join(out, "stats.json"), info2)
        import subprocess
        subprocess.run(f"cd {out} && sha256sum train_* val_* tokenizer.json > SHA256SUMS", shell=True, check=True)
        say(f"{name}: {info2['train']['tokens'] / 1e9:.3f}B unique tokens, {info2['train']['tokens_with_passes'] / 1e9:.3f}B with passes; "
            + ", ".join(f"{k} {v['tokens'] / 1e9:.3f}B x{v['passes']}" for k, v in stats.items()))

    only = args.only.split(",")
    dial_main = D is not None and not args.no_dialogues_in_main
    if "main" in only:
        plan = [("articles", keep["articles"], 3), ("raw", keep["raw"], 4), ("code", keep["code"], 2),
                ("kimi", keep["kimi"], 2), ("agentic", keep["agentic"], 2)]
        if dial_main:
            plan.append(("dialogues", keep["dialogues"], 3))
        corpus(f"{args.name}_main_t8192", 8192, plan, what="main phase of the December run (rows of 8,192; passes in train_repeats.npy)")
    if "cool" in only:
        r = np.random.default_rng(30)
        prio = dict(zip(R.m["rid"].tolist(), R.m["prio"].tolist()))
        ka = keep["articles"]
        hp = np.array([prio.get(int(s), 2) == 0 for s in A.m["sid"][ka]])
        ka = ka[hp]
        # a cap on articles per source document: the largest that keeps the total near 2.5B
        sid = A.m["sid"][ka]
        ka = ka[r.permutation(len(ka))]
        sid = A.m["sid"][ka]
        order = np.argsort(sid, kind="stable")
        ka, sid = ka[order], sid[order]
        first = np.concatenate([[0], np.nonzero(np.diff(sid.astype(np.int64)) != 0)[0] + 1])
        rank = np.arange(len(ka)) - np.repeat(first, np.diff(np.concatenate([first, [len(ka)]])))
        lo, hi = 1, int(rank.max()) + 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if A.lens[ka[rank < mid]].sum() <= 2.5e9:
                lo = mid
            else:
                hi = mid - 1
        a_cool = np.sort(ka[rank < lo])
        info["cool: articles per high-priority source at most"] = lo
        # code: the top by score within each set, in proportion to the set's tokens
        kc = keep["code"]
        c_cool = []
        for sub in range(3):
            ix = kc[C.m["sub"][kc] == sub]
            ix = ix[np.argsort(-C.m["score"][ix], kind="stable")]
            budget = 0.65e9 * C.lens[ix].sum() / C.lens[kc].sum()
            c_cool.append(ix[:int(np.searchsorted(np.cumsum(C.lens[ix]), budget)) + 1])
        c_cool = np.sort(np.concatenate(c_cool))
        plan = [("articles", a_cool, 1), ("raw", keep["raw"], 1), ("code", c_cool, 1),
                ("kimi", pick_tokens(keep["kimi"], K.lens, 0.45e9, r), 1), ("agentic", pick_tokens(keep["agentic"], G.lens, 1.4e9, r), 1)]
        if D is not None:
            plan.append(("dialogues", keep["dialogues"], 1 if dial_main else 3))
        corpus(f"{args.name}_cool_t32768", 32768, plan, what="cooldown of the December run (rows of 32,768)")
    if "sft" in only:
        r = np.random.default_rng(40)
        ok = keep["agentic"][G.m["ok"][keep["agentic"]]]
        plan = [("agentic", pick_tokens(ok, G.lens, 1.3e9, r), 1), ("articles", pick_tokens(keep["articles"], A.lens, 0.2e9, r), 1),
                ("raw", pick_tokens(keep["raw"], R.lens, 0.15e9, r), 1), ("code", pick_tokens(keep["code"], C.lens, 0.05e9, r), 1),
                ("kimi", pick_tokens(keep["kimi"], K.lens, 0.1e9, r), 1)]
        info["sft: successful agentic traces (not held out)"] = f"{len(ok)} ({int(G.lens[ok].sum()) / 1e9:.3f}B tokens)"
        corpus(f"{args.name}_sft_t32768", 32768, plan, sft=True, what="SFT of the December run (rows of 32,768; loss on assistant turns of agentic traces)")
    say("merge done")


dict(ref=step_ref, tok=step_tok, merge=step_merge, heldout=step_heldout)[args.step]()
