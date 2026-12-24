# HISTORICAL (marked 24 Dec 2026): this script built the data of the SFT runs v2-v5 with scripts/sft.py on birget (30 Nov - 2 Dec 2026). Its inputs (mwdf's
# SFT sets, lwsynthgen snapshots, Kimi sets on birget) are no longer kept: birget is retired. Not part of the canonical pipeline.
"""Build the SFT data of scripts/sft.py (README, "SFT"): conversations and pretraining text packed into rows of 4,097
tokens, every document starting at a multiple of 16 (the model's document masking). Runs on a CPU node (numpy,
tiktoken, pyarrow; no torch):

  python3 scripts/sft_prep.py --out <dir> [--workers 32]

The mix (30 Nov 2026, the user):
  mwdf     mwdf's SFT v8 without its identity conversations (mwdf's is_identity_row) and without the source
           procedural_arithmetic, twice (two renders, each with its own draw of the shown reasoning); with --copies N,
           2N renders, and Kimi's selection N renders, the replay N times as many distinct pieces (1 Dec 2026: N 3);
           --kimi_think_extra M: M more passes over Kimi's selection with the last turn's reasoning always shown
           (SFT v5, 2 Dec 2026: M 1; counted in the replay's target like the rest of Kimi)
  kimi     cm00cm/kimi-k2.7-open-perfectblend-regenerated (Kimi K2.7 answers, every assistant turn with reasoning, to
           the conversations of mlabonne/open-perfectblend): every multi-turn conversation and 100,000 single-turn ones
           (as evenly over open-perfectblend's 8 sources as they allow); a conversation longer than a row is cut after
           the last assistant turn that fits; conversations whose assistant turns name Kimi / Moonshot or call
           themselves a model of some company are left out; then the most verbose (reasoning tokens per assistant turn)
           are dropped until the rest render to at most --kimi_tokens (200M)
  replay   10% of all tokens: pieces of the pretraining corpus's documents that the 10-hour run (m1130_005049:
           20,000 steps of 128 rows, seed 0) did not reach; 60% web, 20% LessWrong + Scott, 20% gpt-oss traces;
           every token trained
Rendering (mwdf's chat template, as scripts/sft.py had it): only the last assistant turn may show its reasoning
(probability 1 - --hide); earlier turns are rendered with their answers only, as a chat's history is at inference.
Loss on the assistant turns (from the token after <assistant> through <end_of_turn>; mwdf's "train": false turns not).
Contamination: conversations whose first user turn is one of the pretraining corpus's held-out trace questions
(question hash), or whose user turns share a 13-word sequence with a GSM8K-test or MATH-500 problem, are left out.
Held out: 1 in 100 conversations of mwdf (by id, as before) and of the Kimi selection (by id), packed apart.
Writes <out>/train.npz, val_mwdf.npz, val_kimi.npz (tokens uint16 [rows, 4097], trained uint8 [rows, 4097], starts
uint8 [rows, 256]: 1 where a document begins at that 16-token chunk) and stats.json.
"""
import argparse, base64, collections, fnmatch, glob, hashlib, json, os, re, sys, time
from multiprocessing import Pool
import numpy as np
from local_values import expand   # placeholders in the defaults ($PROJECT, ...): scripts/local.env

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
from src.packing import sequences, pack_passes

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--corpus", default="$PROJECT/pretrain/data/mix_v2_tok32k")
ap.add_argument("--mwdf", default="$WORK/sft_data/mwdf_sft_v8/sft_train.jsonl")
ap.add_argument("--kimi", default="$WORK/sft_data/kimi_pb")
ap.add_argument("--held_qhash", default="$WORK/mix_v2/traces/held.qhash.npy")
ap.add_argument("--gsm8k", default="$WORK/mix_v2/traces_dl/gsm8k/main/test-00000-of-00001.parquet")
ap.add_argument("--kimi_single", type=int, default=100_000)
ap.add_argument("--kimi_tokens", type=int, default=200_000_000)
ap.add_argument("--replay", type=float, default=0.10)
ap.add_argument("--copies", type=int, default=1, help="passes in one file: every copy its own render of Kimi and mwdf (own reasoning draws) and its own replay pieces")
ap.add_argument("--kimi_think_extra", type=int, default=0, help="further passes over Kimi's selection, its reasoning always shown (SFT v5: 1)")
ap.add_argument("--hide", type=float, default=0.3)
ap.add_argument("--seen_rows", type=int, default=20000 * 128, help="rows of the pretraining run (m1130_005049)")
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
for _k, _v in vars(args).items():
    if isinstance(_v, str):
        setattr(args, _k, expand(_v))
T = 4096
ROW = T + 1
os.makedirs(args.out, exist_ok=True)
t_start = time.time()
stats = collections.OrderedDict()


def say(*a):
    print(f"[{time.time() - t_start:6.0f} s]", *a, flush=True)


# ---- the tokenizer (as src/sample.py's, without torch)
spec = json.load(open(os.path.join(args.corpus, "tokenizer.json")))
SPECIAL = dict(spec["special"])
BOS, EOS = spec["bos"], spec["eos"]


def make_enc():
    import tiktoken
    return tiktoken.Encoding(name="corpus", pat_str=spec["pattern"],
                             mergeable_ranks={base64.b64decode(t): r for r, t in enumerate(spec["tokens"])},
                             special_tokens={**SPECIAL, "<|endoftext|>": EOS}, explicit_n_vocab=len(spec["tokens"]) + len(SPECIAL) + 1)


ENC = None


def enc(s):
    global ENC
    if ENC is None:
        ENC = make_enc()
    return np.array(ENC.encode_ordinary(s), dtype=np.uint16) if s else np.zeros(0, np.uint16)


# ---- contamination: held-out trace questions (hash), GSM8K test and MATH-500 problems (13-word sequences)
WS = re.compile(r"\s+")
GRAM = re.compile(r"[a-z0-9]+")
qhash = lambda q: int.from_bytes(hashlib.sha1(WS.sub(" ", q).strip().lower().encode()).digest()[:8], "little")
gram_key = lambda g: hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest()


def grams(text, n=13):
    w = GRAM.findall(text.lower())
    return {gram_key(w[i:i + n]) for i in range(len(w) - n + 1)}


HELD_Q = set(np.load(args.held_qhash).tolist())
EVAL_G = set()


def load_evals():
    import pyarrow.parquet as pq
    gsm = pq.read_table(args.gsm8k).column("question").to_pylist()
    from huggingface_hub import hf_hub_download
    m500 = [json.loads(l)["problem"] for l in open(hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset"))]
    for q in gsm + m500:
        EVAL_G.update(grams(q))
    return len(gsm), len(m500)


def contaminated(user_texts):
    if user_texts and qhash(user_texts[0]) in HELD_Q:
        return "held-out trace question"
    for u in user_texts:
        if grams(u) & EVAL_G:
            return "GSM8K / MATH-500 overlap"
    return None


SELF = re.compile(r"\b(kimi|moonshot)\b|\bI(?:'m| am) (?:ChatGPT|Claude|Qwen|Gemini|GPT-?\d|Llama|DeepSeek)\b|"
                  r"\b(?:I(?:'m| am)|as) an? (?:AI |large )?(?:language )?model (?:developed|created|made|trained|built) by\b", re.I)


# ---- rendering: messages [(role, content, reasoning or None, trained)] -> encoded pieces -> ids, trained flags
def encode_conv(msgs):
    out = []
    for role, content, reasoning, tr in msgs:
        if role == "assistant" and reasoning is not None:
            out.append((role, enc(content), enc(reasoning), enc("\n " + content), tr))
        else:
            out.append((role, enc(content), None, None, tr))
    return out


SEP, SEP_THINK, THINK0 = None, None, None


def render(pieces, show):
    """mwdf's template; only the last assistant turn shows its reasoning, if show and it has some."""
    global SEP, SEP_THINK, THINK0
    if SEP is None:
        SEP, SEP_THINK, THINK0 = enc("\n"), enc("\n think "), enc(" think ")
    last = max((i for i, p in enumerate(pieces) if p[0] == "assistant"), default=-1)
    ids, tr = [np.array([BOS], np.uint16)], [np.zeros(1, np.uint8)]
    def put(a, t):
        a = np.asarray(a, np.uint16); ids.append(a); tr.append(np.full(len(a), t, np.uint8))
    for i, (role, content, reason, after, t) in enumerate(pieces):
        think = role == "assistant" and i == last and show and reason is not None
        if i:
            put(SEP_THINK if think else SEP, 0)
        elif think:
            put(THINK0, 0)
        if role == "user":
            put([SPECIAL["<user>"]], 0); put(content, 0); put([SPECIAL["<end_of_turn>"]], 0)
        else:
            put([SPECIAL["<assistant>"]], 0)
            if think:
                put([SPECIAL["<think>"]], t); put(reason, t); put([SPECIAL["</think>"]], t); put(after, t)
            else:
                put(content, t)
            put([SPECIAL["<end_of_turn>"]], t)
    put([EOS], 0)
    return np.concatenate(ids), np.concatenate(tr)


def fit(pieces):
    """The longest prefix ending with an assistant turn that renders (its last turn's reasoning shown) within T
    tokens; None if not even the first exchange does."""
    best = None
    for i, p in enumerate(pieces):
        if p[0] == "assistant":
            if len(render(pieces[:i + 1], True)[0]) <= T:
                best = i + 1
            else:
                break
    return None if best is None else pieces[:best]


def keyhash(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


# ---- Kimi: the selection, from metadata only
def kimi_meta(path):
    """(id, user turns, system?) of every record of one shard."""
    out = []
    for line in open(path):
        r = json.loads(line)
        c = r["conversations"]
        out.append((r["id"], sum(m["role"] == "user" for m in c), any(m["role"] not in ("user", "assistant") for m in c)))
    return out


IDRE = re.compile(r'\{"id":\s*(\d+)')


def kimi_work(job):
    """The selected records of one shard: filtered, encoded, cut to a row. Returns (id, pieces, reasoning tokens per
    assistant turn, user turns) and a counter of what was left out."""
    path, wanted = job
    wanted = set(wanted)
    got, drop = [], collections.Counter()
    for line in open(path):
        m = IDRE.match(line)
        if m is None or int(m.group(1)) not in wanted:
            continue
        r = json.loads(line)
        assert r["id"] in wanted
        c = r["conversations"]
        users = [m["content"] for m in c if m["role"] == "user"]
        why = contaminated(users)
        if why:
            drop[why] += 1; continue
        if any(SELF.search((m.get("content") or "") + " " + (m.get("reasoning_content") or "")) for m in c if m["role"] == "assistant"):
            drop["self-identification"] += 1; continue
        msgs = [(m["role"], m.get("content") or "", m.get("reasoning_content") if m["role"] == "assistant" else None, 1) for m in c]
        pieces = encode_conv(msgs)
        cut = fit(pieces)
        if cut is None:
            drop["first exchange longer than a row"] += 1; continue
        if len(cut) < len(pieces):
            drop["cut after the last assistant turn that fits (kept)"] += 1
        a = [p for p in cut if p[0] == "assistant"]
        verb = sum(len(p[2]) if p[2] is not None else 0 for p in a) / len(a)
        got.append((r["id"], cut, verb, sum(p[0] == "user" for p in cut)))
    return got, drop


# ---- mwdf
IDENTITY = ("sft_identity_handwritten_trajs/*", "identity.jsonl", "jevrl_identity.jsonl", "sft_ds_identity_1000",
            "sft_single_turn_effort1_identity", "sft_v5:identity", "jevrl_warm_id_*.jsonl", "templated_identity:*",
            "haiku_property_questions:*", "haiku_identity_unknowns:*")


def mwdf_work(lines):
    got, drop = [], collections.Counter()
    for line in lines:
        r = json.loads(line)
        src = r.get("source")
        if isinstance(src, str) and any(fnmatch.fnmatchcase(src, p) for p in IDENTITY):
            drop["identity"] += 1; continue
        if r["dataset"] == "procedural_arithmetic":
            drop["procedural_arithmetic"] += 1; continue
        why = contaminated([m["content"] for m in r["messages"] if m["role"] == "user"])
        if why:
            drop[why] += 1; continue
        msgs = [(m["role"], m.get("content") or "", m.get("reasoning"), int(m.get("train", True))) for m in r["messages"]]
        pieces = encode_conv(msgs)
        if len(render(pieces, False)[0]) > T:
            drop["longer than a row"] += 1; continue
        key = f"{r['dataset']}/{r.get('id')}/{r.get('sample', '')}"
        got.append((key, r["dataset"], pieces))
    return got, drop


def draw(pieces, rng):
    """Rendered with the last turn's reasoning shown with probability 1 - hide (hidden if it would not fit)."""
    show = bool(rng.random() >= args.hide)
    ids, tr = render(pieces, show)
    if len(ids) > T:
        ids, tr = render(pieces, False)
    return ids, tr


def shown(pieces):
    """Rendered with the last turn's reasoning shown (hidden only if it would not fit)."""
    ids, tr = render(pieces, True)
    if len(ids) > T:
        ids, tr = render(pieces, False)
    return ids, tr


def pack(items, rng, open_max=64):
    """Documents (ids, trained) into rows of ROW tokens, each starting at a multiple of 16 (first fit among the open
    rows, the fullest closed when one more is needed). The rest of a row: end-of-text, not trained."""
    U = T // 16
    rows, open_rows = [], []
    for k in rng.permutation(len(items)):
        ids, tr = items[k]
        need = -(-len(ids) // 16)
        for o in open_rows:
            if o[0] + need <= U:
                break
        else:
            if len(open_rows) == open_max:
                rows.append(open_rows.pop(max(range(len(open_rows)), key=lambda i: open_rows[i][0])))
            o = [0, []]
            open_rows.append(o)
        o[1].append(k)
        o[0] += need
    rows += open_rows
    R = len(rows)
    tok = np.full((R, ROW), EOS, np.uint16)
    trn = np.zeros((R, ROW), np.uint8)
    st = np.zeros((R, U), np.uint8)
    order = rng.permutation(R)
    for j, r in enumerate(order):
        p = 0
        for k in rows[r][1]:
            ids, tr = items[k]
            tok[j, p:p + len(ids)] = ids
            trn[j, p:p + len(ids)] = tr
            st[j, p // 16] = 1
            p += -(-len(ids) // 16) * 16
    return tok, trn, st


def save(name, tok, trn, st):
    np.savez(os.path.join(args.out, name), tokens=tok, trained=trn, starts=st)
    n_doc = int(st.sum())
    stats[name] = dict(rows=len(tok), documents=n_doc, trained=int(trn.sum()), trained_frac=float(trn.mean()))
    say(f"{name}: {len(tok)} rows, {n_doc} documents, {int(trn.sum()) / 1e6:.1f}M trained tokens")


if __name__ == "__main__":
    rng = np.random.default_rng(args.seed)
    n_gsm, n_m500 = load_evals()
    stats["contamination"] = dict(held_out_trace_questions=len(HELD_Q), gsm8k_test=n_gsm, math500=n_m500, grams=len(EVAL_G))
    say(f"contamination sets: {len(HELD_Q)} held-out trace questions, {n_gsm} GSM8K test + {n_m500} MATH-500 problems")

    # Kimi: the selection
    shards = sorted(glob.glob(os.path.join(args.kimi, "kimi-k2.7-open-perfectblend.shard*of4.jsonl")))
    with Pool(len(shards)) as pool:
        meta = [m for part in pool.map(kimi_meta, shards) for m in part]
    import pyarrow.parquet as pq
    src_files = sorted(glob.glob(os.path.join(args.kimi, "open_perfectblend", "data", "*.parquet")))
    source = [s for f in src_files for s in pq.read_table(f, columns=["source"]).column("source").to_pylist()]
    multi = [i for i, u, sysr in meta if u >= 2 and not sysr]
    single_by = collections.defaultdict(list)
    for i, u, sysr in meta:
        if u == 1 and not sysr:
            single_by[source[i]].append(i)
    quota, left, chosen = {}, args.kimi_single, {}
    srcs = sorted(single_by, key=lambda s: len(single_by[s]))
    for j, s in enumerate(srcs):                           # as evenly as the sources allow
        q = min(len(single_by[s]), left // (len(srcs) - j))
        chosen[s] = rng.choice(single_by[s], q, replace=False).tolist()
        left -= q
    single = [i for s in srcs for i in chosen[s]]
    stats["kimi_selection"] = dict(records=len(meta), with_other_roles=sum(m[2] for m in meta), multi_turn=len(multi),
                                   single_turn_per_source={s: len(chosen[s]) for s in srcs},
                                   single_turn_available={s: len(single_by[s]) for s in srcs})
    say(f"Kimi: {len(meta)} records, {len(multi)} multi-turn, {len(single)} single-turn chosen: " + json.dumps(stats["kimi_selection"]["single_turn_per_source"]))
    sel = set(multi) | set(single)
    # which ids are in which shard (ids are input indices: contiguous ranges per shard)
    jobs = []
    bounds = json.load(open(os.path.join(args.kimi, "generation_manifest.json")))["shards"]
    for b in bounds:
        ids = [i for i in sel if b["input_start"] <= i < b["input_end_exclusive"]]
        step = max(1, len(ids) // (args.workers // len(bounds) or 1) + 1)
        for k in range(0, len(ids), step):
            jobs.append((os.path.join(args.kimi, b["file"]), ids[k:k + step]))
    with Pool(args.workers) as pool:
        parts = pool.map(kimi_work, jobs)
    kimi, kdrop = [], collections.Counter()
    for got, drop in parts:
        kimi += got; kdrop.update(drop)
    kimi.sort(key=lambda x: x[0])
    stats["kimi_filter"] = dict(kept=len(kimi), **kdrop)
    say(f"Kimi after filters: {len(kimi)} ({dict(kdrop)})")
    # held out: 1 in 100 by id; the rest rendered (one draw each), then the most verbose dropped to the token budget
    k_held = [x for x in kimi if keyhash(f"kimi/{x[0]}") % 100 == 0]
    k_train = [x for x in kimi if keyhash(f"kimi/{x[0]}") % 100 != 0]
    k_items = [(x, draw(x[1], rng)) for x in k_train]
    order = sorted(range(len(k_items)), key=lambda j: k_items[j][0][2])        # least verbose first
    total, keep = 0, []
    for j in order:
        n = len(k_items[j][1][0])
        if total + n > args.kimi_tokens:
            break
        total += n; keep.append(j)
    kept = [k_items[j] for j in keep]
    k_extra = [draw(x[0][1], rng) for _ in range(args.copies - 1) for x in kept]     # further copies: new renders
    k_think = [shown(x[0][1]) for _ in range(args.kimi_think_extra) for x in kept]    # extra passes, reasoning shown
    cutoff = k_items[order[len(keep)]][0][2] if len(keep) < len(order) else None
    stats["kimi_train"] = dict(conversations=len(kept), dropped_most_verbose=len(order) - len(keep), tokens=total,
                               multi_turn=sum(x[0][3] >= 2 for x in kept), single_turn=sum(x[0][3] == 1 for x in kept),
                               verbosity_cutoff_reasoning_tokens_per_turn=cutoff,
                               trained_tokens=int(sum(x[1][1].sum() for x in kept)))
    say("Kimi training set: " + json.dumps(stats["kimi_train"]))
    k_held_items = [draw(x[1], rng) for x in k_held if x[2] <= (cutoff if cutoff is not None else 1e18)]

    # mwdf, twice
    lines = open(args.mwdf).read().splitlines()
    chunks = [lines[k:k + 2000] for k in range(0, len(lines), 2000)]
    with Pool(args.workers) as pool:
        parts = pool.map(mwdf_work, chunks)
    mw, mdrop = [], collections.Counter()
    for got, drop in parts:
        mw += got; mdrop.update(drop)
    m_held = [x for x in mw if int(hashlib.sha1(x[0].encode()).hexdigest()[:8], 16) % 100 == 0]
    m_train = [x for x in mw if int(hashlib.sha1(x[0].encode()).hexdigest()[:8], 16) % 100 != 0]
    m_items = [draw(x[2], rng) for _ in range(2 * args.copies) for x in m_train]
    m_held_items = [draw(x[2], rng) for x in m_held]
    m_tokens = sum(len(i[0]) for i in m_items)
    stats["mwdf"] = dict(read=len(lines), kept=len(mw), held_out=len(m_held), train_conversations=len(m_train), copies=2 * args.copies,
                         tokens=m_tokens, trained_tokens=int(sum(i[1].sum() for i in m_items)), **mdrop,
                         per_source=dict(collections.Counter(x[1] for x in m_train)))
    say("mwdf: " + json.dumps({k: v for k, v in stats["mwdf"].items() if k != "per_source"}))

    # replay: pieces of documents the pretraining run did not reach
    offsets = np.load(os.path.join(args.corpus, "train_offsets.npy"))
    srcs_doc = np.load(os.path.join(args.corpus, "train_sources.npy"))
    starts, lengths = sequences(offsets, T)
    seg_start, seg_len, row_ptr, passes = pack_passes(starts, lengths, T, args.seen_rows + 128, seed=0)
    seen = np.unique(seg_start[:row_ptr[args.seen_rows]])
    unseen = ~np.isin(starts, seen)
    doc = np.searchsorted(offsets, starts, side="right") - 1
    cat = np.where(srcs_doc[doc] == 0, 0, np.where(srcs_doc[doc] == 3, 2, 1))      # web, LessWrong + Scott, traces
    k_all = total + sum(len(i[0]) for i in k_extra) + sum(len(i[0]) for i in k_think)
    want_total = (k_all + m_tokens) * args.replay / (1 - args.replay)     # distinct pieces: each copy its own
    arr = np.memmap(os.path.join(args.corpus, "train_tokens.bin"), dtype="<u2", mode="r")
    r_items, r_stats = [], {}
    for c, name, share in ((0, "web", 0.6), (1, "lesswrong_scott", 0.2), (2, "traces", 0.2)):
        pool_idx = np.flatnonzero(unseen & (cat == c))
        rng.shuffle(pool_idx)
        got = 0
        for j in pool_idx:
            if got >= want_total * share:
                break
            s, l = int(starts[j]), min(int(lengths[j]), T - 1)
            ids = np.array(arr[s:s + l + 1], dtype=np.uint16)
            tr = np.ones(len(ids), np.uint8); tr[0] = 0
            r_items.append((ids, tr)); got += len(ids)
        r_stats[name] = dict(tokens=got, pieces_available=len(pool_idx))
    stats["replay"] = dict(target_tokens=int(want_total), seen_rows=args.seen_rows, seen_pieces=int(len(seen)),
                           unseen_pieces=int(unseen.sum()), **r_stats)
    say("replay: " + json.dumps(stats["replay"]))

    # pack and save
    train_items = [x[1] for x in kept] + k_extra + k_think + m_items + r_items
    stats["copies"] = args.copies
    stats["kimi_think_extra"] = dict(passes=args.kimi_think_extra, tokens=int(sum(len(i[0]) for i in k_think)),
                                     trained_tokens=int(sum(i[1].sum() for i in k_think)),
                                     with_reasoning=int(sum((i[0] == SPECIAL["<think>"]).any() for i in k_think)))
    stats["train_tokens_total"] = int(sum(len(i[0]) for i in train_items))
    stats["tokens_by_part"] = dict(kimi=int(k_all), mwdf=int(m_tokens), replay=int(sum(len(i[0]) for i in r_items)))
    save("train.npz", *pack(train_items, rng))
    save("val_mwdf.npz", *pack(m_held_items, rng))
    save("val_kimi.npz", *pack(k_held_items, rng))
    stats["seconds"] = time.time() - t_start
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    say("done")
