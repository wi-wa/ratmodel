# HISTORICAL (marked 24 Dec 2026): this script built cool_v1_t32768, the cooldown corpus of the first run (m1208_161822, 8 Dec 2026), on birget. Its inputs
# (kimi_traces' agentic traces on birget, cool_v1_work) are no longer kept: birget is retired. cool_v1_t32768 stays on Olivia.
# The canonical pipeline is scripts/run23/build.py (from the Hugging Face dataset).
"""cool_v1: the corpus of the cooldown of the mix_v3 run (8 Dec 2026, the user; README "The cooldown"), rows of 32,768,
built on birget from the agentic traces (kimi_traces' traces_filter/agentic_cleaned_traces_sft: five public agentic sets
and the user's web-agent episodes, cleaned) and replay of mix_v3_t8192.

  cool_build.py agentic    every trace in mwdf's chat template, with tools (the user approved this format on 8 Dec):
                             <bos>[<tool>[tool definitions, JSON]</tool>\\n]<user>task<end_of_turn>
                             \\n think <assistant><think>reasoning</think>\\n text<tool>{"name": .., "arguments": ..}</tool><end_of_turn>
                             \\n<tool>tool output</tool>
                             \\n think <assistant>...<eos>
                           A tool call is a <tool>{json}</tool> block at the end of its assistant turn (several calls: several
                           blocks); a tool result is a <tool>..</tool> block of its own between turns; the definitions (if the
                           trace has any) come first. Arguments are given as JSON when they parse, else as the raw string. An
                           assistant turn without reasoning: \\n<assistant>text..<end_of_turn>. Traces whose id hashes into
                           1 / --held_every are held out (val_agentic).
  cool_build.py merge      the training documents: every agentic trace (not held out) once, and replay of mix_v3_t8192's
                           documents (its blocks of at most 8,193 tokens) so that replay is --replay_share of the corpus:
                           all of raw once, the rest split between kimi and articles 0.6 : 0.75 (the plan of 8 Dec), drawn at
                           random (seed 0). Documents longer than a row are not cut here: train.py cuts them into sequences
                           of 32,768 (src/packing.py). All shuffled (seed 0) into train_tokens.bin, train_offsets.npy,
                           train_sources.npy (0 articles, 1 kimi, 2 raw, 3 agentic). Held-out sets: mix_v3_t8192's (articles
                           first, kimi, web, lesswrong, scott, traces) and val_agentic; the headline weighs articles, kimi,
                           raw (on lesswrong and scott as in mix_v3) and agentic by their share of the training tokens.
Every step can be run again: what is finished is kept.
"""
import argparse, base64, collections, hashlib, json, os, shutil, time
from multiprocessing import Pool
import numpy as np
from local_values import expand   # placeholders in the defaults ($PROJECT, ...): scripts/local.env

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["agentic", "merge"])
ap.add_argument("--traces", default="$BIRGET_ROOT/traces/agentic_cleaned_traces_sft/agentic_cleaned_traces_sft.jsonl")
ap.add_argument("--replay", default="$BIRGET_ROOT/train/data/mix_v3_t8192")
ap.add_argument("--work", default="$BIRGET_ROOT/train/data/cool_v1_work")
ap.add_argument("--out", default="$BIRGET_ROOT/train/data/cool_v1_t32768")
ap.add_argument("--workers", type=int, default=96)
ap.add_argument("--chunk_mb", type=int, default=32)
ap.add_argument("--held_every", type=int, default=1000, help="one trace in this many (by the hash of its id) is held out")
ap.add_argument("--replay_share", type=float, default=0.55)
ap.add_argument("--T", type=int, default=32768)
args = ap.parse_args()
for _k, _v in vars(args).items():
    if isinstance(_v, str):
        setattr(args, _k, expand(_v))
SEED = 0
spec = json.load(open(os.path.join(args.replay, "tokenizer.json")))
SP = dict(spec["special"])
BOS, EOS = spec["bos"], spec["eos"]
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


ENC = None


def enc(s):
    global ENC
    if ENC is None:
        import tiktoken
        ENC = tiktoken.Encoding(name="corpus", pat_str=spec["pattern"],
                                mergeable_ranks={base64.b64decode(t): r for r, t in enumerate(spec["tokens"])},
                                special_tokens={}, explicit_n_vocab=len(spec["tokens"]))
    return ENC.encode_ordinary(s) if s else []


def js(o):
    return json.dumps(o, ensure_ascii=False)


def render(r):
    """One trace in the template above: token ids, statistics."""
    st = collections.Counter()
    ids = [BOS]
    first = True
    tools = [t.get("function", t) for t in (r.get("tools") or [])]
    if tools:
        ids += [SP["<tool>"]] + enc(js(tools)) + [SP["</tool>"]]
        first = False
        st["traces with tool definitions"] += 1
    for m in r["messages"]:
        role, content = m["role"], m.get("content") or ""
        if not isinstance(content, str):
            content = js(content)
        if role == "assistant":
            reason = m.get("reasoning_content") or ""
            think = reason.strip() != ""
            ids += enc(("\n think " if think else "\n") if not first else (" think " if think else ""))
            ids += [SP["<assistant>"]]
            if think:
                ids += [SP["<think>"]] + enc(reason) + [SP["</think>"]] + enc("\n " + content)
            else:
                ids += enc(content)
                st["assistant turns without reasoning"] += 1
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        st["tool calls with arguments that are not JSON"] += 1
                ids += [SP["<tool>"]] + enc(js({"name": f.get("name"), "arguments": a})) + [SP["</tool>"]]
                st["tool calls"] += 1
            ids += [SP["<end_of_turn>"]]
            st["assistant turns"] += 1
        elif role == "user":
            ids += enc("" if first else "\n") + [SP["<user>"]] + enc(content) + [SP["<end_of_turn>"]]
            st["user turns"] += 1
        elif role == "tool":
            ids += enc("" if first else "\n") + [SP["<tool>"]] + enc(content) + [SP["</tool>"]]
            st["tool results"] += 1
        else:
            raise ValueError(f"role {role!r}")
        first = False
    return ids + [EOS], st


def held(tid):
    return int.from_bytes(hashlib.blake2b(tid.encode(), digest_size=8).digest(), "little") % args.held_every == 0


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


SOURCES = ["nemotron", "openresearcher", "openthoughts", "termgrade", "open_swe", "qwen_agentic"]


def agentic_work(job):
    path, a, b, k = job
    out = os.path.join(args.work, "agentic", f"{k:05d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    toks, lens, srcs, hold = [], [], [], []
    st = collections.Counter()
    for line in lines(path, a, b):
        r = json.loads(line)
        ids, s = render(r)
        st.update(s)
        toks.append(np.asarray(ids, dtype=np.uint16)); lens.append(len(ids))
        srcs.append(SOURCES.index(r["source"])); hold.append(held(r["id"]))
        st["traces"] += 1
        st["tokens " + r["source"]] += len(ids)
        st["k2 tokens " + r["source"]] += int(r.get("n_tokens") or 0)
    np.save(out + "_tokens.npy", np.concatenate(toks) if toks else np.zeros(0, np.uint16))
    np.savez(out + "_meta.npz", lens=np.asarray(lens, np.int64), src=np.asarray(srcs, np.int8), held=np.asarray(hold, bool))
    json.dump(dict(st), open(out + ".json.tmp", "w"))
    os.replace(out + ".json.tmp", out + ".json")
    return dict(st)


def step_agentic():
    os.makedirs(os.path.join(args.work, "agentic"), exist_ok=True)
    size, stepb = os.path.getsize(args.traces), args.chunk_mb << 20
    jobs = [(args.traces, a, min(a + stepb, size), k) for k, a in enumerate(range(0, size, stepb))]
    say(f"{len(jobs)} chunks of {args.traces} ({size / 1e9:.2f} GB)")
    tot = collections.Counter()
    with Pool(args.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(agentic_work, jobs)):
            tot.update(st)
            if (i + 1) % 20 == 0:
                say(f"{i + 1}/{len(jobs)} chunks, {tot['traces']} traces")
    json.dump(dict(chunks=len(jobs), **tot), open(os.path.join(args.work, "agentic.json"), "w"), indent=1)
    say("agentic done:", json.dumps(dict(tot)))


def step_merge():
    T = args.T
    nchunks = json.load(open(os.path.join(args.work, "agentic.json")))["chunks"]
    nbytes = np.zeros(32768, np.int64)
    nbytes[:len(spec["tokens"])] = [len(base64.b64decode(t)) for t in spec["tokens"]]
    # agentic: all chunks into memory
    at, al, asrc, ah = [], [], [], []
    for k in range(nchunks):
        p = os.path.join(args.work, "agentic", f"{k:05d}")
        at.append(np.load(p + "_tokens.npy")); m = np.load(p + "_meta.npz")
        al.append(m["lens"]); asrc.append(m["src"]); ah.append(m["held"])
    atok = np.concatenate(at); alen = np.concatenate(al); asrc = np.concatenate(asrc); ahold = np.concatenate(ah)
    aoff = np.concatenate([[0], np.cumsum(alen)])
    a_train = np.nonzero(~ahold)[0]
    a_held = np.nonzero(ahold)[0]
    A = int(alen[a_train].sum())
    say(f"agentic: {len(alen)} traces, {aoff[-1] / 1e9:.3f}B tokens; held out {len(a_held)} ({int(alen[a_held].sum())} tokens); "
        f"training {len(a_train)} ({A / 1e9:.3f}B)")
    # replay from mix_v3_t8192
    rtok = np.memmap(os.path.join(args.replay, "train_tokens.bin"), dtype="<u2", mode="r")
    roff = np.load(os.path.join(args.replay, "train_offsets.npy"))
    rsrc = np.load(os.path.join(args.replay, "train_sources.npy"))
    rlen = np.diff(roff)
    R = A * args.replay_share / (1 - args.replay_share)
    raw_all = int(rlen[rsrc == 2].sum())
    rest = R - raw_all
    want = {0: rest * 0.75 / 1.35, 1: rest * 0.6 / 1.35}
    rng = np.random.default_rng(SEED)
    pick = {2: np.nonzero(rsrc == 2)[0]}
    for s, w in want.items():
        ids = rng.permutation(np.nonzero(rsrc == s)[0])
        cum = np.cumsum(rlen[ids])
        pick[s] = np.sort(ids[:int(np.searchsorted(cum, w)) + 1])
    for s in pick:
        say(f"replay source {s}: {len(pick[s])} documents, {int(rlen[pick[s]].sum()) / 1e9:.3f}B tokens of {int(rlen[rsrc == s].sum()) / 1e9:.3f}B")
    # all documents, shuffled: (kind, index); kind 3 agentic, else the replay source
    docs = [np.stack([np.full(len(a_train), 3), a_train], 1)] + [np.stack([np.full(len(v), s), v], 1) for s, v in pick.items()]
    docs = np.concatenate(docs)
    docs = docs[np.random.default_rng(SEED + 1).permutation(len(docs))]
    isag = docs[:, 0] == 3
    lens = np.empty(len(docs), np.int64)
    lens[isag] = alen[docs[isag, 1]]
    lens[~isag] = rlen[docs[~isag, 1]]
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    os.makedirs(args.out, exist_ok=True)
    out = np.memmap(os.path.join(args.out, "train_tokens.bin.tmp"), dtype="<u2", mode="w+", shape=(int(offsets[-1]),))
    stats = {n: dict(documents=0, tokens=0, bytes=0) for n in ("articles", "kimi", "raw", "agentic")}
    names = {0: "articles", 1: "kimi", 2: "raw", 3: "agentic"}
    for i, (kind, j) in enumerate(docs.tolist()):
        seg = atok[aoff[j]:aoff[j + 1]] if kind == 3 else rtok[roff[j]:roff[j + 1]]
        out[offsets[i]:offsets[i + 1]] = seg
        if i % 500000 == 0:
            say(f"written {i}/{len(docs)} documents")
    out.flush()
    for kind, n in names.items():
        sel = docs[:, 0] == kind
        stats[n]["documents"] = int(sel.sum())
        stats[n]["tokens"] = int(lens[sel].sum())
    # bytes per source (the headline's weights)
    tokv = np.asarray(out)
    srcv = np.repeat(docs[:, 0].astype(np.int8), lens)
    for kind, n in names.items():
        stats[n]["bytes"] = int(np.bincount(tokv[srcv == kind], minlength=32768) @ nbytes)
    del srcv, tokv
    os.replace(os.path.join(args.out, "train_tokens.bin.tmp"), os.path.join(args.out, "train_tokens.bin"))
    np.save(os.path.join(args.out, "train_offsets.npy"), offsets)
    np.save(os.path.join(args.out, "train_sources.npy"), np.asarray([0, 1, 2, 3], np.int8)[docs[:, 0]])
    # held out: mix_v3_t8192's sets and val_agentic
    for f in os.listdir(args.replay):
        if f.startswith("val_"):
            shutil.copy(os.path.join(args.replay, f), os.path.join(args.out, f))
    shutil.copy(os.path.join(args.replay, "tokenizer.json"), os.path.join(args.out, "tokenizer.json"))
    vt = np.concatenate([atok[aoff[j]:aoff[j + 1]] for j in a_held])
    vo = np.concatenate([[0], np.cumsum(alen[a_held])]).astype(np.int64)
    vt.astype("<u2").tofile(os.path.join(args.out, "val_agentic_tokens.bin"))
    np.save(os.path.join(args.out, "val_agentic_offsets.npy"), vo)
    old = json.load(open(os.path.join(args.replay, "stats.json")))
    tot_t = sum(s["tokens"] for s in stats.values()); tot_b = sum(s["bytes"] for s in stats.values())
    lw = old["held_out_weights"]["lesswrong"]["tokens"] / (old["held_out_weights"]["lesswrong"]["tokens"] + old["held_out_weights"]["scott"]["tokens"])
    w = {"articles": stats["articles"], "kimi": stats["kimi"], "agentic": stats["agentic"]}
    weights = {n: dict(tokens=v["tokens"] / tot_t, bytes=v["bytes"] / tot_b) for n, v in w.items()}
    weights["lesswrong"] = dict(tokens=lw * stats["raw"]["tokens"] / tot_t, bytes=lw * stats["raw"]["bytes"] / tot_b)
    weights["scott"] = dict(tokens=(1 - lw) * stats["raw"]["tokens"] / tot_t, bytes=(1 - lw) * stats["raw"]["bytes"] / tot_b)
    weights["web"] = weights["traces"] = dict(tokens=0.0, bytes=0.0)
    ag = json.load(open(os.path.join(args.work, "agentic.json")))
    st = dict(what="cool_v1: the cooldown corpus of the mix_v3 run (scripts/cool_build.py)", rule=__doc__, row_tokens=T,
              vocab=32768, special=spec["special"], bos=BOS, eos=EOS,
              train=dict(tokens=tot_t, documents=len(docs), sources=["articles", "kimi", "raw", "agentic"], **stats),
              held_out=dict(agentic=dict(documents=len(a_held), tokens=int(vo[-1])), mix_v3=f"the val_* files of {args.replay}"),
              held_out_sets=old["held_out_sets"] + ["agentic"], held_out_first=old["held_out_first"], held_out_weights=weights,
              held_out_rule="headline = articles, kimi, raw (on lesswrong and scott as in mix_v3) and agentic weighted by their share "
                            "of the training tokens (bytes for bits per byte); web and traces weight 0",
              build=dict(agentic=ag, replay=args.replay, replay_share=args.replay_share, seed=SEED, held_every=args.held_every,
                         traces=args.traces))
    json.dump(st, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    say("merge done:", json.dumps(dict(train=st["train"], held_out=st["held_out"]), indent=None))


if __name__ == "__main__":
    dict(agentic=step_agentic, merge=step_merge)[args.step]()
