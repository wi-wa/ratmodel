"""Build SFT mix 2 (1 Dec 2026, the user): SFT mix 1 (scripts/sft_prep.py) plus lwsynthgen's data. Runs on a CPU
(numpy, tiktoken; no torch):

  python3 scripts/sft_prep_lw.py --mix1 <sft_mix1 folder> --lw <lwsynthgen folder> --corpus <mix_v2_tok32k> --out <dir>

The mix:
  (mix 1 + lwsynthgen's dialogues) twice   mix 1's packed rows as they are, twice (its own 10% pretraining replay
           repeated: the corpus is not on birget); lwsynthgen's dialogues (outputs/corpus/sft.jsonl, "messages") in
           mwdf's chat template, user and assistant turns alternating, loss on the assistant turns, no reasoning; a
           dialogue longer than a row is cut after the last assistant turn that fits; two copies
  articles  all of lwsynthgen's generated articles (outputs/corpus/pretrain.jsonl, "text"), once, every token trained
  raw       lwsynthgen's source corpus (raw_data/*.jsonl, 31 sources) until it is --raw_frac (10%) of all tokens:
           every document of Project Lawful, HPMOR and Scott Alexander (scott_acx, scott_ssc, scott_lesswrong,
           scott_squid314, unsong; the user, 1 Dec), then documents of the other sources drawn at random (each source
           in proportion to its size) for the rest; title, body, then the comments depth-first (a reply after its
           parent), every token trained
Documents longer than a row (articles, raw) are cut into pieces of 4,096 tokens; every piece is its own document.
Contamination: a document (for a generated one: its source text, "user_input") that shares a 13-word sequence with
the pretraining corpus's held-out LessWrong or Scott documents is left out (so that held-out set stays clean).
Held out: 1 in 100 dialogues (by source/rank/generation) and 1 in 100 raw documents of the other sources (by
source/id), packed apart:
val_lwdial.npz, val_lwraw.npz (the raw one cut to --val_raw_rows rows); val_mwdf.npz and val_kimi.npz are mix 1's.
Writes <out>/train.npz, val_*.npz (as sft_prep.py) and stats.json.

The copies are options (1 Dec 2026, SFT v3: --mix1_copies 2 --dial_copies 2; SFT v4: --mix1_copies 1 on a mix 1 built
with sft_prep.py --copies 3, --dial_copies 3 --allof_copies 2 --thread_copies 2; SFT v5: a mix 1 built with
--copies 3 --kimi_think_extra 1, --dial_copies 3 --allof_copies 2 --thread_copies 4 --raw_all). The raw share counts
all copies. --raw_all: every raw document once instead of the --raw_frac share (the all-of sources --allof_copies times).
  threads   (--thread_copies > 0) LessWrong comment threads as dialogues (the user, 1 Dec): for every post of
           raw_data/lesswrong.jsonl and every top-level comment with a reply, the longest chain of replies under it (of
           equal length the one with the most text); the first user turn is the post's title, its first --thread_ctx
           (256) tokens and the comment, then the replies alternate assistant, user, ...; loss on the assistant turns;
           cut after the last assistant turn that fits a row; a chain with a comment below --thread_min_karma (0), a
           deleted or retracted comment left out of the tree. Threads of the raw LessWrong posts held out (val_lwraw's
           1 in 100) are held out too: val_lwthread.
"""
import argparse, base64, collections, glob, hashlib, json, os, re, shutil, sys, time
from multiprocessing import Pool
import numpy as np
sys.setrecursionlimit(100000)

ap = argparse.ArgumentParser()
ap.add_argument("--mix1", required=True)
ap.add_argument("--lw", required=True)
ap.add_argument("--corpus", required=True, help="the pretraining corpus folder: tokenizer.json, held-out LessWrong / Scott")
ap.add_argument("--out", required=True)
ap.add_argument("--raw_frac", type=float, default=0.10)
ap.add_argument("--raw_all", action="store_true", help="every raw document once (but the held-out ones), instead of --raw_frac")
ap.add_argument("--mix1_copies", type=int, default=2)
ap.add_argument("--dial_copies", type=int, default=2, help="copies of lwsynthgen's dialogues")
ap.add_argument("--allof_copies", type=int, default=1, help="copies of the all-of raw sources (Scott, Project Lawful, HPMOR)")
ap.add_argument("--thread_copies", type=int, default=0, help="copies of the LessWrong comment threads (0: none)")
ap.add_argument("--thread_ctx", type=int, default=256, help="tokens of the post in a thread's first user turn")
ap.add_argument("--thread_min_karma", type=float, default=0.0)
ap.add_argument("--val_raw_rows", type=int, default=128)
ap.add_argument("--workers", type=int, default=48)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="test: at most this many records of each kind")
args = ap.parse_args()
T = 4096
ROW = T + 1
U = T // 16
os.makedirs(args.out, exist_ok=True)
t_start = time.time()
stats = collections.OrderedDict()


def say(*a):
    print(f"[{time.time() - t_start:6.0f} s]", *a, flush=True)


spec = json.load(open(os.path.join(args.corpus, "tokenizer.json")))
SPECIAL = dict(spec["special"])
BOS, EOS = spec["bos"], spec["eos"]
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
    return np.array(get_enc().encode_ordinary(s), dtype=np.uint16) if s else np.zeros(0, np.uint16)


# ---- contamination: 13-word sequences of the pretraining corpus's held-out LessWrong and Scott documents
GRAM = re.compile(r"[a-z0-9]+")
gram_key = lambda g: hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest()


def grams(text, n=13):
    w = GRAM.findall(text.lower())
    return {gram_key(w[i:i + n]) for i in range(len(w) - n + 1)}


HELD_G = set()


def load_held():
    n = 0
    for name in ("lesswrong", "scott"):
        tk = np.fromfile(os.path.join(args.corpus, f"val_{name}_tokens.bin"), dtype="<u2")
        off = np.load(os.path.join(args.corpus, f"val_{name}_offsets.npy"))
        for a, b in zip(off[:-1], off[1:]):
            ids = [int(i) for i in tk[a:b] if i < EOS and i not in SPECIAL.values()]
            HELD_G.update(grams(get_enc().decode(ids))); n += 1
    return n


def keyhash(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


# ---- rendering (mwdf's template, as sft_prep.py, without reasoning)
def render(turns):
    """turns [(role, ids)] -> ids, trained (the assistant turns from the token after <assistant> through <end_of_turn>)."""
    ids, tr = [np.array([BOS], np.uint16)], [np.zeros(1, np.uint8)]
    sep = enc("\n")
    def put(a, t):
        a = np.asarray(a, np.uint16); ids.append(a); tr.append(np.full(len(a), t, np.uint8))
    for i, (role, c) in enumerate(turns):
        if i:
            put(sep, 0)
        if role == "user":
            put([SPECIAL["<user>"]], 0); put(c, 0); put([SPECIAL["<end_of_turn>"]], 0)
        else:
            put([SPECIAL["<assistant>"]], 0); put(c, 1); put([SPECIAL["<end_of_turn>"]], 1)
    put([EOS], 0)
    return np.concatenate(ids), np.concatenate(tr)


def pieces(ids):
    """A document's tokens (with <bos> and end-of-text) cut into pieces of at most T (a row's 4,096 positions); all
    trained but the first."""
    out = []
    for a in range(0, len(ids), T):
        p = ids[a:a + T]
        if len(p) < 2:
            break
        tr = np.ones(len(p), np.uint8); tr[0] = 0
        out.append((p, tr))
    return out


def doc_ids(text):
    return np.concatenate([np.array([BOS], np.uint16), enc(text), np.array([EOS], np.uint16)])


# ---- workers
def dial_work(lines):
    got, drop = [], collections.Counter()
    for line in lines:
        r = json.loads(line)
        if grams(r.get("user_input") or "") & HELD_G:
            drop["source overlaps the held-out LessWrong / Scott"] += 1; continue
        msgs = r["messages"]
        if any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)):
            drop["roles do not alternate user, assistant"] += 1; continue
        turns = [(m["role"], enc(m["content"])) for m in msgs]
        best = None
        for i in range(1, len(turns), 2):                    # the longest prefix ending with an assistant turn that fits
            if len(render(turns[:i + 1])[0]) <= T:
                best = i + 1
            else:
                break
        if best is None:
            drop["first exchange longer than a row"] += 1; continue
        if best < len(turns):
            drop["cut after the last assistant turn that fits (kept)"] += 1
        key = f"{r['source']}/{r['rank']}/{r['generation_idx']}"
        got.append((key, r["source"], render(turns[:best])))
    return got, drop


def art_work(lines):
    got, drop = [], collections.Counter()
    for line in lines:
        r = json.loads(line)
        if grams(r.get("user_input") or "") & HELD_G:
            drop["source overlaps the held-out LessWrong / Scott"] += 1; continue
        if not r.get("text"):
            drop["empty"] += 1; continue
        got.append((r["source"], pieces(doc_ids(r["text"]))))
    return got, drop


ALL_OF = {"project_lawful", "hpmor", "scott_acx", "scott_ssc", "scott_lesswrong", "scott_squid314", "unsong"}


def fmt_raw(r):
    parts = [r.get("title") or "", r.get("body") or ""]
    cs = [c for c in (r.get("comments") or []) if (c.get("body") or "").strip() and not c.get("deleted")]
    kids = collections.defaultdict(list)
    ids = {c.get("id") for c in cs}
    for c in cs:
        kids[c.get("parent_id") if c.get("parent_id") in ids else None].append(c)
    order = []
    def walk(p, depth):
        for c in kids.get(p, []):
            order.append((c, depth)); walk(c.get("id"), depth + 1)
    walk(None, 0)
    if order:
        parts.append("Comments")
        parts += [("Comment:\n" if d == 0 else "Reply:\n") + c["body"].strip() for c, d in order]
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def raw_work(docs):
    got, drop = [], collections.Counter()
    for src, rid, text in docs:
        if grams(text) & HELD_G:
            drop["overlaps the held-out LessWrong / Scott"] += 1; continue
        got.append((src, rid, pieces(doc_ids(text))))
    return got, drop


def thread_work(lines):
    """The threads of some LessWrong posts: (held out?, (ids, trained)) and a counter of what was left out."""
    got, drop = [], collections.Counter()
    for line in lines:
        r = json.loads(line)
        held = keyhash(f"lwraw/lesswrong/{r.get('id')}") % 100 == 0
        cs = [c for c in (r.get("comments") or []) if (c.get("body") or "").strip() and not c.get("deleted") and not c.get("retracted")]
        ids = {c["id"] for c in cs}
        kids = collections.defaultdict(list)
        for c in cs:
            kids[c.get("parent_id") if c.get("parent_id") in ids else None].append(c)
        memo = {}
        def longest(c):
            if c["id"] not in memo:
                best = [c]
                for k in kids.get(c["id"], []):
                    p = [c] + longest(k)
                    if len(p) > len(best) or (len(p) == len(best) and sum(len(x["body"]) for x in p) > sum(len(x["body"]) for x in best)):
                        best = p
                memo[c["id"]] = best
            return memo[c["id"]]
        tops = [c for c in kids.get(None, []) if kids.get(c["id"])]
        if not tops:
            continue
        body = enc(r.get("body") or "")
        excerpt = get_enc().decode(body[:args.thread_ctx].tolist()).strip() + (" [...]" if len(body) > args.thread_ctx else "")
        head = f"Post: {(r.get('title') or '').strip()}\n\n{excerpt}\n\nComment:\n"
        for c in tops:
            chain = longest(c)
            if any((x.get("karma") or 0) < args.thread_min_karma for x in chain):
                drop["a comment below the karma floor"] += 1; continue
            if grams(excerpt + " " + " ".join(x["body"] for x in chain)) & HELD_G:
                drop["overlaps the held-out LessWrong / Scott"] += 1; continue
            turns = [("user", enc(head + chain[0]["body"].strip()))]
            turns += [("assistant" if i % 2 == 1 else "user", enc(x["body"].strip())) for i, x in enumerate(chain) if i]
            best = None
            for i in range(1, len(turns), 2):
                if len(render(turns[:i + 1])[0]) <= T:
                    best = i + 1
                else:
                    break
            if best is None:
                drop["first exchange longer than a row"] += 1; continue
            if best < len(turns):
                drop["last comment(s) cut (odd length or row full)"] += 1
            got.append((held, render(turns[:best])))
    return got, drop


def pack(items, rng, open_max=64):
    """As sft_prep.py: documents (ids, trained) into rows of ROW tokens, each starting at a multiple of 16."""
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
    for j, r in enumerate(rng.permutation(R)):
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
    stats[name] = dict(rows=len(tok), documents=int(st.sum()), trained=int(trn.sum()), trained_frac=float(trn.mean()))
    say(f"{name}: {len(tok)} rows, {int(st.sum())} documents, {int(trn.sum()) / 1e6:.1f}M trained tokens")


def chunks(xs, n):
    return [xs[k:k + n] for k in range(0, len(xs), n)]


if __name__ == "__main__":
    rng = np.random.default_rng(args.seed)
    n_held = load_held()
    stats["contamination"] = dict(held_out_documents=n_held, grams=len(HELD_G))
    say(f"held-out LessWrong + Scott: {n_held} documents, {len(HELD_G)} 13-word sequences")
    pool = Pool(args.workers)                     # (forked: the workers have HELD_G)

    # dialogues
    lines = [l for l in open(os.path.join(args.lw, "outputs/corpus/sft.jsonl"), newline="\n").read().split("\n") if l.strip()]
    lines = lines[:args.limit] if args.limit else lines
    dial, ddrop = [], collections.Counter()
    for got, drop in pool.map(dial_work, chunks(lines, 100)):
        dial += got; ddrop.update(drop)
    keys = collections.Counter(k for k, _, _ in dial)
    d_held = [x for x in dial if keyhash("lwdial/" + x[0]) % 100 == 0]
    d_train = [x for x in dial if keyhash("lwdial/" + x[0]) % 100 != 0]
    d_tokens = sum(len(x[2][0]) for x in d_train)
    stats["dialogues"] = dict(read=len(lines), kept=len(dial), duplicate_keys=sum(v - 1 for v in keys.values()),
                              held_out=len(d_held), train=len(d_train), tokens=d_tokens,
                              trained_tokens=int(sum(x[2][1].sum() for x in d_train)), **ddrop,
                              per_source=dict(collections.Counter(x[1] for x in d_train)))
    say("dialogues: " + json.dumps({k: v for k, v in stats["dialogues"].items() if k != "per_source"}))

    # articles
    lines = [l for l in open(os.path.join(args.lw, "outputs/corpus/pretrain.jsonl"), newline="\n").read().split("\n") if l.strip()]
    lines = lines[:args.limit] if args.limit else lines
    arts, adrop = [], collections.Counter()
    for got, drop in pool.map(art_work, chunks(lines, 100)):
        arts += got; adrop.update(drop)
    a_items = [p for _, ps in arts for p in ps]
    a_tokens = sum(len(p[0]) for p in a_items)
    stats["articles"] = dict(read=len(lines), kept=len(arts), pieces=len(a_items), tokens=a_tokens, **adrop,
                             per_source=dict(collections.Counter(s for s, _ in arts)))
    say("articles: " + json.dumps({k: v for k, v in stats["articles"].items() if k != "per_source"}))

    # LessWrong threads
    t_train, t_held, tdrop = [], [], collections.Counter()
    if args.thread_copies:
        lines = [l for l in open(os.path.join(args.lw, "raw_data/lesswrong.jsonl"), newline="\n").read().split("\n") if l.strip()]
        lines = lines[:args.limit] if args.limit else lines
        for got, drop in pool.map(thread_work, chunks(lines, 100)):
            tdrop.update(drop)
            for held, item in got:
                (t_held if held else t_train).append(item)
    t_tokens = sum(len(x[0]) for x in t_train)
    stats["threads"] = dict(copies=args.thread_copies, train=len(t_train), held_out=len(t_held), tokens=t_tokens,
                            trained_tokens=int(sum(x[1].sum() for x in t_train)),
                            turns_hist=dict(collections.Counter(int((x[0] == SPECIAL["<user>"]).sum() + (x[0] == SPECIAL["<assistant>"]).sum()) for x in t_train)),
                            **tdrop)
    say("threads: " + json.dumps({k: v for k, v in stats["threads"].items() if k != "turns_hist"}))

    # mix 1: its tokens (documents, as its stats count them; all its own copies)
    s1 = json.load(open(os.path.join(args.mix1, "stats.json")))
    m1_tokens = s1.get("train_tokens_total") or (s1["kimi_train"]["tokens"] + s1["mwdf"]["tokens"] + sum(v["tokens"] for k, v in s1["replay"].items() if isinstance(v, dict)))
    rest = args.mix1_copies * m1_tokens + args.dial_copies * d_tokens + a_tokens + args.thread_copies * t_tokens
    raw_total = rest * args.raw_frac / (1 - args.raw_frac)            # all raw, the all-of sources' copies included
    say(f"mix 1 {m1_tokens / 1e6:.1f}M tokens (x{args.mix1_copies}), dialogues {d_tokens / 1e6:.1f}M (x{args.dial_copies}), "
        f"articles {a_tokens / 1e6:.1f}M, threads {t_tokens / 1e6:.1f}M (x{args.thread_copies}) -> raw {raw_total / 1e6:.1f}M tokens")

    # raw: every document, formatted; held out 1 in 100; the rest in random order until the target
    docs, per_src_chars = [], collections.Counter()
    for f in sorted(glob.glob(os.path.join(args.lw, "raw_data/*.jsonl"))):
        src = os.path.basename(f)[:-6]
        for k, line in enumerate(open(f)):
            if args.limit and k >= args.limit:
                break
            r = json.loads(line)
            text = fmt_raw(r)
            if text:
                docs.append((src, str(r.get("id", k)), text)); per_src_chars[src] += len(text)
    forced = [d for d in docs if d[0] in ALL_OF]
    other = [d for d in docs if d[0] not in ALL_OF]
    r_held = [d for d in other if keyhash(f"lwraw/{d[0]}/{d[1]}") % 100 == 0]
    r_pool = [d for d in other if keyhash(f"lwraw/{d[0]}/{d[1]}") % 100 != 0]
    r_items, r_tok, r_drop, r_src, used = [], 0, collections.Counter(), collections.Counter(), 0
    for got, drop in pool.map(raw_work, chunks(forced, 50)):       # all of these, whatever the target
        r_drop.update({"all-of sources: " + k: v for k, v in drop.items()})
        for src, rid, ps in got:
            r_items += ps; r_tok += sum(len(p[0]) for p in ps); r_src[src] += 1; used += 1
    forced_tok = r_tok
    r_items = r_items * args.allof_copies; r_tok *= args.allof_copies
    raw_target = float("inf") if args.raw_all else raw_total
    say(f"raw, all of {sorted(ALL_OF)}: {used} documents, {forced_tok / 1e6:.1f}M tokens x{args.allof_copies} ({dict(r_drop)})")
    order = rng.permutation(len(r_pool))
    for blk in chunks(order.tolist(), 20000):
        if r_tok >= raw_target:
            break
        for got, drop in pool.map(raw_work, chunks([r_pool[i] for i in blk], 200)):
            r_drop.update(drop)
            for src, rid, ps in got:
                if r_tok >= raw_target:
                    break
                r_items += ps; r_tok += sum(len(p[0]) for p in ps); r_src[src] += 1; used += 1
    stats["raw"] = dict(documents=len(docs), all_of=sorted(ALL_OF), all_of_documents=len(forced), all_of_tokens=forced_tok,
                        all_of_copies=args.allof_copies, other_tokens=r_tok - forced_tok * args.allof_copies,
                        held_out=len(r_held), pool=len(r_pool), used=used, pieces=len(r_items),
                        tokens=r_tok, target=None if args.raw_all else int(raw_target), **r_drop, per_source_used=dict(r_src),
                        per_source_chars=dict(per_src_chars))
    say("raw: " + json.dumps({k: v for k, v in stats["raw"].items() if not k.startswith("per_source")}))
    rh_items = []
    for got, drop in pool.map(raw_work, chunks(r_held, 50)):
        for _, _, ps in got:
            rh_items += ps
    pool.close()

    # pack the new documents; then mix 1's rows (copies) and the new rows, shuffled
    new_items = [x[2] for x in d_train] * args.dial_copies + a_items + r_items + t_train * args.thread_copies
    nt, nr, ns = pack(new_items, rng)
    say(f"new rows: {len(nt)}")
    m1 = np.load(os.path.join(args.mix1, "train.npz"))
    mt, mr, ms = m1["tokens"], m1["trained"], m1["starts"]
    if args.limit:
        mt, mr, ms = mt[:args.limit], mr[:args.limit], ms[:args.limit]
    tok = np.concatenate([mt] * args.mix1_copies + [nt]); trn = np.concatenate([mr] * args.mix1_copies + [nr]); st = np.concatenate([ms] * args.mix1_copies + [ns])
    perm = rng.permutation(len(tok))
    tok, trn, st = tok[perm], trn[perm], st[perm]
    assert st[:, 0].all(), "a row must begin with a document"
    save("train.npz", tok, trn, st)
    parts = dict(mix1=args.mix1_copies * m1_tokens, dialogues=args.dial_copies * d_tokens, articles=a_tokens,
                 threads=args.thread_copies * t_tokens, raw=r_tok)
    stats["train_parts"] = dict(mix1_rows=int(len(mt)), mix1_copies=args.mix1_copies, new_rows=int(len(nt)), tokens=parts,
                                raw_share=r_tok / sum(parts.values()))
    say("parts: " + json.dumps(stats["train_parts"]))
    save("val_lwdial.npz", *pack([x[2] for x in d_held], rng))
    vt, vr, vs = pack(rh_items, rng)
    save("val_lwraw.npz", vt[:args.val_raw_rows], vr[:args.val_raw_rows], vs[:args.val_raw_rows])
    if t_held:
        vt, vr, vs = pack(t_held, rng)
        save("val_lwthread.npz", vt[:args.val_raw_rows], vr[:args.val_raw_rows], vs[:args.val_raw_rows])
    for k in ("val_mwdf.npz", "val_kimi.npz"):
        shutil.copy(os.path.join(args.mix1, k), os.path.join(args.out, k))
    stats["mix1"] = s1
    stats["seconds"] = time.time() - t_start
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    say("done")
