# HISTORICAL (marked 24 Dec 2026): this script built sft_v1_t32768, the SFT corpus of the first run (m1209_073133, 9 Dec 2026), on birget from cool_build.py's
# cool_v1_work, which is no longer kept (birget is retired). sft_v1_t32768 stays on Olivia. The canonical pipeline is
# scripts/run23/build.py (from the Hugging Face dataset).
"""sft_v1: the SFT corpus after the cooldown of the mix_v3 run (9 Dec 2026, the plan of 8 Dec; README "SFT after the
cooldown"), rows of 32,768, built on birget from what cool_build.py already tokenized (the agentic traces in the tool
format of the cooldown, cool_v1_work/agentic) and replay of mix_v3_t8192.

  sft_build.py success   one flag per agentic trace, in the order of cool_v1_work's chunks (same 32 MB chunks): the trace
                         is a success / complete trajectory:
                           open_swe        meta.resolved == 1
                           termgrade       meta.reward == 1.0 and meta.status == "scored"
                           openthoughts    meta.result is None (no AgentTimeoutError / ContextLengthExceeded / ...)
                           qwen_agentic    meta.end_reason == "final_answer" with a final answer
                           openresearcher  meta.status == "success" (all of them)
                           nemotron        all (an SFT set, no outcome field)
  sft_build.py merge     the training documents: successful agentic traces not held out (cool_v1's held-out rule), drawn at
                         random (seed 20) up to --agentic_tokens; replay of mix_v3_t8192 documents the cooldown did NOT use:
                         Kimi --kimi_tokens, articles --articles_tokens; raw --raw_tokens drawn from all of raw (the
                         cooldown used all of it). Shuffled (seed 1) into train_tokens.bin, train_offsets.npy,
                         train_sources.npy (0 articles, 1 kimi, 2 raw, 3 agentic) and train_trained.bin: one byte per token,
                         1 if the token is a trained target. Agentic traces: only the assistant turns (from the token after
                         <assistant> through <end_of_turn>: reasoning, text and tool calls; not the tool definitions, the
                         user turns, the tool results, the " think " before <assistant>, the end-of-text); replay: every
                         token (the plan: "assistant turns only on traces, all tokens on replay").
                         Held-out sets: cool_v1's (articles first, kimi, web, lesswrong, scott, traces, agentic: all tokens,
                         comparable with the cooldown) and agentic_asst (the same 133 traces, assistant tokens only:
                         val_agentic_asst_trained.bin). The headline weighs articles, kimi, raw (on lesswrong / scott) and
                         agentic_asst by their share of the trained tokens.
Every step can be run again: what is finished is kept.
"""
import argparse, base64, json, os, shutil, time
from multiprocessing import Pool
import numpy as np
from local_values import expand   # placeholders in the defaults ($PROJECT, ...): scripts/local.env

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["success", "merge"])
ap.add_argument("--traces", default="$BIRGET_ROOT/traces/agentic_cleaned_traces_sft/agentic_cleaned_traces_sft.jsonl")
ap.add_argument("--replay", default="$BIRGET_ROOT/train/data/mix_v3_t8192")
ap.add_argument("--cool", default="$BIRGET_ROOT/train/data/cool_v1_t32768")
ap.add_argument("--cool_work", default="$BIRGET_ROOT/train/data/cool_v1_work")
ap.add_argument("--work", default="$BIRGET_ROOT/train/data/sft_v1_work")
ap.add_argument("--out", default="$BIRGET_ROOT/train/data/sft_v1_t32768")
ap.add_argument("--workers", type=int, default=48)
ap.add_argument("--chunk_mb", type=int, default=32, help="must be cool_build.py's (the chunks of cool_v1_work)")
ap.add_argument("--agentic_tokens", type=float, default=0.796e9)
ap.add_argument("--kimi_tokens", type=float, default=0.1e9)
ap.add_argument("--articles_tokens", type=float, default=0.075e9)
ap.add_argument("--raw_tokens", type=float, default=0.025e9)
args = ap.parse_args()
for _k, _v in vars(args).items():
    if isinstance(_v, str):
        setattr(args, _k, expand(_v))
SEED = 0
spec = json.load(open(os.path.join(args.cool, "tokenizer.json")))
SP = dict(spec["special"])
BOS, EOS, ASSIST, EOT = spec["bos"], spec["eos"], SP["<assistant>"], SP["<end_of_turn>"]
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


def ok(r):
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


def lines(path, a, b):                                   # (cool_build.py's: the same traces per chunk)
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


def success_work(job):
    path, a, b, k = job
    out = os.path.join(args.work, "success", f"{k:05d}.npy")
    if not os.path.exists(out):
        np.save(out + ".tmp.npy", np.asarray([ok(json.loads(line)) for line in lines(path, a, b)], bool))
        os.replace(out + ".tmp.npy", out)
    f = np.load(out)
    n = len(np.load(os.path.join(args.cool_work, "agentic", f"{k:05d}_meta.npz"))["lens"])
    assert len(f) == n, f"chunk {k}: {len(f)} traces here, {n} in cool_v1_work"
    return len(f), int(f.sum())


def step_success():
    os.makedirs(os.path.join(args.work, "success"), exist_ok=True)
    size, stepb = os.path.getsize(args.traces), args.chunk_mb << 20
    jobs = [(args.traces, a, min(a + stepb, size), k) for k, a in enumerate(range(0, size, stepb))]
    assert len(jobs) == json.load(open(os.path.join(args.cool_work, "agentic.json")))["chunks"], "other chunks than cool_v1_work's"
    with Pool(args.workers) as pool:
        got = pool.map(success_work, jobs)
    say(f"success: {sum(g[1] for g in got)} of {sum(g[0] for g in got)} traces")


def trained_of(tok):
    """1 for the tokens of assistant turns after <assistant> through <end_of_turn> (a stream of whole documents)."""
    i = np.arange(len(tok))
    la = np.maximum.accumulate(np.where(tok == ASSIST, i, -1))
    le = np.maximum.accumulate(np.where((tok == EOT) | (tok == BOS), i, -1))
    le = np.concatenate([[-1], le[:-1]])                 # the last closing token before each position
    return ((la >= 0) & (la < i) & (la > le)).astype(np.uint8)


def step_merge():
    nchunks = json.load(open(os.path.join(args.cool_work, "agentic.json")))["chunks"]
    nbytes = np.zeros(32768, np.int64)
    nbytes[:len(spec["tokens"])] = [len(base64.b64decode(t)) for t in spec["tokens"]]
    at, al, asrc, ah, aok = [], [], [], [], []
    for k in range(nchunks):
        p = os.path.join(args.cool_work, "agentic", f"{k:05d}")
        at.append(np.load(p + "_tokens.npy")); m = np.load(p + "_meta.npz")
        al.append(m["lens"]); asrc.append(m["src"]); ah.append(m["held"])
        aok.append(np.load(os.path.join(args.work, "success", f"{k:05d}.npy")))
    atok, alen, asrc, ahold, aok = map(np.concatenate, (at, al, asrc, ah, aok))
    aoff = np.concatenate([[0], np.cumsum(alen)])
    atr = trained_of(atok)
    names_a = ["nemotron", "openresearcher", "openthoughts", "termgrade", "open_swe", "qwen_agentic"]
    for s, n in enumerate(names_a):
        sel = (asrc == s) & ~ahold
        say(f"agentic {n}: {int(sel.sum())} traces ({int(alen[sel].sum()) / 1e6:.1f}M tokens), success {int((sel & aok).sum())} "
            f"({int(alen[sel & aok].sum()) / 1e6:.1f}M)")
    cand = np.nonzero(aok & ~ahold)[0]
    cand = cand[np.random.default_rng(SEED + 20).permutation(len(cand))]
    a_pick = np.sort(cand[:int(np.searchsorted(np.cumsum(alen[cand]), args.agentic_tokens)) + 1])
    # the cooldown's replay picks (cool_build.py merge, reproduced) are left out
    rtok = np.memmap(os.path.join(args.replay, "train_tokens.bin"), dtype="<u2", mode="r")
    roff = np.load(os.path.join(args.replay, "train_offsets.npy"))
    rsrc = np.load(os.path.join(args.replay, "train_sources.npy"))
    rlen = np.diff(roff)
    cool = json.load(open(os.path.join(args.cool, "stats.json")))
    A = cool["train"]["agentic"]["tokens"]
    R = A * 0.55 / (1 - 0.55)
    rest = R - int(rlen[rsrc == 2].sum())
    rng = np.random.default_rng(SEED)
    used = {}
    for s, w in {0: rest * 0.75 / 1.35, 1: rest * 0.6 / 1.35}.items():
        ids = rng.permutation(np.nonzero(rsrc == s)[0])
        used[s] = ids[:int(np.searchsorted(np.cumsum(rlen[ids]), w)) + 1]
    for s, n in ((0, "articles"), (1, "kimi")):
        assert len(used[s]) == cool["train"][n]["documents"], f"the cooldown's {n} picks were not reproduced"
    rng = np.random.default_rng(SEED + 10)
    pick = {}
    for s, w in ((0, args.articles_tokens), (1, args.kimi_tokens), (2, args.raw_tokens)):
        ids = np.setdiff1d(np.nonzero(rsrc == s)[0], used.get(s, []))
        ids = ids[rng.permutation(len(ids))]
        pick[s] = np.sort(ids[:int(np.searchsorted(np.cumsum(rlen[ids]), w)) + 1])
    docs = np.concatenate([np.stack([np.full(len(a_pick), 3), a_pick], 1)] + [np.stack([np.full(len(v), s), v], 1) for s, v in pick.items()])
    docs = docs[np.random.default_rng(SEED + 1).permutation(len(docs))]
    isag = docs[:, 0] == 3
    lens = np.empty(len(docs), np.int64)
    lens[isag] = alen[docs[isag, 1]]
    lens[~isag] = rlen[docs[~isag, 1]]
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    os.makedirs(args.out, exist_ok=True)
    tok = np.empty(int(offsets[-1]), np.uint16)
    trn = np.ones(int(offsets[-1]), np.uint8)
    for i, (kind, j) in enumerate(docs.tolist()):
        a, b = offsets[i], offsets[i + 1]
        if kind == 3:
            tok[a:b] = atok[aoff[j]:aoff[j + 1]]
            trn[a:b] = atr[aoff[j]:aoff[j + 1]]
        else:
            tok[a:b] = rtok[roff[j]:roff[j + 1]]
    trn[offsets[:-1]] = 0                               # a document's first token is no target
    names = {0: "articles", 1: "kimi", 2: "raw", 3: "agentic"}
    srcv = np.repeat(docs[:, 0].astype(np.int8), lens)
    stats = {}
    for kind, n in names.items():
        sel = docs[:, 0] == kind
        tsel = (srcv == kind) & (trn == 1)
        stats[n] = dict(documents=int(sel.sum()), tokens=int(lens[sel].sum()), trained_tokens=int(tsel.sum()),
                        trained_bytes=int(np.bincount(tok[tsel], minlength=32768) @ nbytes))
    del srcv
    tok.astype("<u2").tofile(os.path.join(args.out, "train_tokens.bin"))
    trn.tofile(os.path.join(args.out, "train_trained.bin"))
    np.save(os.path.join(args.out, "train_offsets.npy"), offsets)
    np.save(os.path.join(args.out, "train_sources.npy"), np.asarray([0, 1, 2, 3], np.int8)[docs[:, 0]])
    # held out: cool_v1's sets, and agentic_asst
    for f in os.listdir(args.cool):
        if f.startswith("val_") or f == "tokenizer.json":
            shutil.copy(os.path.join(args.cool, f), os.path.join(args.out, f))
    vt = np.fromfile(os.path.join(args.cool, "val_agentic_tokens.bin"), dtype="<u2")
    shutil.copy(os.path.join(args.cool, "val_agentic_tokens.bin"), os.path.join(args.out, "val_agentic_asst_tokens.bin"))
    shutil.copy(os.path.join(args.cool, "val_agentic_offsets.npy"), os.path.join(args.out, "val_agentic_asst_offsets.npy"))
    vtr = trained_of(vt)
    vtr.tofile(os.path.join(args.out, "val_agentic_asst_trained.bin"))
    tt = sum(s["trained_tokens"] for s in stats.values()); tb = sum(s["trained_bytes"] for s in stats.values())
    ow = cool["held_out_weights"]
    lw = ow["lesswrong"]["tokens"] / (ow["lesswrong"]["tokens"] + ow["scott"]["tokens"])
    w = {n: dict(tokens=stats[n]["trained_tokens"] / tt, bytes=stats[n]["trained_bytes"] / tb) for n in ("articles", "kimi")}
    w["agentic_asst"] = dict(tokens=stats["agentic"]["trained_tokens"] / tt, bytes=stats["agentic"]["trained_bytes"] / tb)
    w["lesswrong"] = dict(tokens=lw * stats["raw"]["trained_tokens"] / tt, bytes=lw * stats["raw"]["trained_bytes"] / tb)
    w["scott"] = dict(tokens=(1 - lw) * stats["raw"]["trained_tokens"] / tt, bytes=(1 - lw) * stats["raw"]["trained_bytes"] / tb)
    w["web"] = w["traces"] = w["agentic"] = dict(tokens=0.0, bytes=0.0)
    st = dict(what="sft_v1: the SFT corpus after the cooldown of the mix_v3 run (scripts/sft_build.py)", rule=__doc__,
              row_tokens=32768, vocab=32768, special=spec["special"], bos=BOS, eos=EOS,
              train=dict(tokens=int(offsets[-1]), trained_tokens=tt, documents=len(docs), sources=list(names.values()), **stats),
              held_out=dict(agentic=cool["held_out"]["agentic"], agentic_asst=dict(trained_tokens=int(vtr.sum())),
                            cool_v1=f"the val_* files of {args.cool}"),
              held_out_sets=cool["held_out_sets"] + ["agentic_asst"], held_out_first=cool["held_out_first"], held_out_weights=w,
              held_out_rule="headline = articles, kimi, raw (on lesswrong and scott) and agentic_asst (assistant tokens of the "
                            "held-out traces) weighted by their share of the trained tokens (bytes for bits per byte); agentic "
                            "(all tokens), web and traces weight 0",
              build=dict(agentic_tokens=args.agentic_tokens, kimi_tokens=args.kimi_tokens, articles_tokens=args.articles_tokens,
                         raw_tokens=args.raw_tokens, success_traces=int(aok.sum()), seed=SEED, cool=args.cool, replay=args.replay))
    json.dump(st, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    say("merge done:", json.dumps(st["train"]), "| held out agentic_asst trained", int(vtr.sum()), "of", len(vt))


if __name__ == "__main__":
    dict(success=step_success, merge=step_merge)[args.step]()
