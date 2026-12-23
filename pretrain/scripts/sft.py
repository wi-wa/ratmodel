"""Supervised fine-tuning of a pretraining checkpoint on packed conversations (README, "SFT").

  python3 scripts/sft.py --ckpt <pretraining ckpt> --data <scripts/sft_prep.py output> --log sft.jsonl [--gpus 2]
  python3 scripts/sft.py ... --stop_after 30          the run's schedule, but end after 30 steps (tests)

The model, the optimizer (Muon and Adam with the pretraining's per-group knobs, the router's selection bias; with
several GPUs train.py's sharded step, src/parallel.py) and the lr schedule (warmup, flat, the last --decay_frac falling
linearly to zero) are those of scripts/train.py; the weights come from a checkpoint of a pretraining run (its
optimizer state is not used: fresh momentum). The data comes packed (scripts/sft_prep.py): rows of 4,097 tokens, every
document (a conversation, or a piece of pretraining text) starting at a multiple of 16, a flag per token whether it is
trained. Documents are masked from each other (FastModel.docs: no KDA state or filter history and no attention crosses
from one into the next). One pass over the rows, --rows per step. The loss is the mean over the step's trained tokens.
lr: --lr_factor times the pretraining run's peak lr, moved by its batch_horizon rule to --rows rows and by its
steps_horizon rule from --steps_ref steps (the first SFT run's length, where the factor was chosen) to this run's.
Every --eval_every steps and at step 0 and the end (process 0; the others wait for it): the loss on the held-out
conversations (every val_*.npz; the conversation loss is val_mwdf + val_kimi), the pretraining corpus's held-out loss
(as train.py's), and completions of the samples (bf16, the fast model's forward on the whole sequence for every new
token, all prompts at once; sampled at TEMPERATURE with fixed random numbers, as src/sample.py; no greedy since 1 Dec). Weights (master, bias, config) are saved at the
fractions --save_at of the run.
"""
import argparse, dataclasses, json, math, os, sys, time
from src import parallel
RANK, WORLD = parallel.start()
if RANK:
    sys.stdout = open(os.devnull, "w")
import numpy as np
import torch
from src.config import Config, data_dir
from src.fast_model import FastModel
from src.optim import Optimizer
from src.packing import sequences, pack_all
from src import sample as S
from src import kernels as K

PEAK = {8: 312e12}.get(torch.cuda.get_device_capability()[0], 989.4e12)   # dense bf16 peak, FLOP/s: A100, else H100 / H200
from src.sft_prompts import PROMPTS                     # (the sample prompts: src/sft_prompts.py)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="a pretraining checkpoint (scripts/train.py --ckpt_dir): its weights and config")
ap.add_argument("--data", required=True, help="scripts/sft_prep.py's (or sft_prep_lw.py's) output folder: train.npz, val_*.npz (val_mwdf, val_kimi at least)")
ap.add_argument("--corpus", default=data_dir(), help="the pretraining corpus folder: its held-out files and tokenizer")
ap.add_argument("--rows", type=int, default=32, help="rows of 4,096 tokens per step")
ap.add_argument("--lr_factor", type=float, default=0.1, help="times the pretraining run's peak lr (moved to --rows and this run's length)")
ap.add_argument("--steps_ref", type=int, default=1883, help="the run length the factor was chosen at (steps_horizon rule from there)")
ap.add_argument("--warmup", type=int, default=150)
ap.add_argument("--decay_frac", type=float, default=0.5)
ap.add_argument("--eval_every", type=int, default=200)
ap.add_argument("--save_at", default="0.5,0.7,0.85,1.0", help="fractions of the run at which the weights are saved")
ap.add_argument("--ckpt_dir", default=None)
ap.add_argument("--new_tokens", type=int, default=S.NEW_TOKENS)
ap.add_argument("--stop_after", type=int, default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpus", type=int, default=1)
ap.add_argument("--log", default=None)
ap.add_argument("--warm", type=int, default=3, help="steps left out of the throughput average")
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(args.seed)
T = 4096

# ---- the pretraining run: config (and, below, its weights)
t0 = time.perf_counter()
state = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
pre = json.loads(state["config"])
pre["adam_betas"] = tuple(pre["adam_betas"])
pcfg = Config(**pre)
assert pcfg.ctx == T, "the SFT data has rows of 4,096 tokens"

# ---- the data
VALS = sorted(f[:-4] for f in os.listdir(args.data) if f.startswith("val_") and f.endswith(".npz"))   # val_mwdf, val_kimi (+ more)
D = {k: dict(np.load(os.path.join(args.data, f"{k}.npz"))) for k in ["train"] + VALS}      # (read once)
train_tok, train_tr, train_st = D["train"]["tokens"], D["train"]["trained"], D["train"]["starts"]
total = len(train_tok) // args.rows
if args.rows % WORLD:
    sys.exit(f"--rows {args.rows} must be a multiple of --gpus {WORLD}")
mine = args.rows // WORLD
peak = pcfg.lr * pcfg.lr_scale()
lr = peak * (args.rows / pcfg.batch_seqs) ** pcfg.batch_horizon * (total / args.steps_ref) ** pcfg.steps_horizon * args.lr_factor
stats = json.load(open(os.path.join(args.data, "stats.json")))
print(f"data {args.data}: {len(train_tok)} training rows ({100 * train_tr.mean():.1f}% of positions trained), {total} steps of "
      f"{args.rows} rows" + (f" ({mine} on each of {WORLD} GPUs)" if WORLD > 1 else "")
      + "; held out: " + ", ".join(f"{k[4:]} {len(D[k]['tokens'])} rows" for k in VALS), flush=True)
cfg = dataclasses.replace(pcfg, batch_seqs=args.rows, micro_seqs=0, total_steps=total, warmup_steps=args.warmup,
                          decay_frac=args.decay_frac, lr=lr, steps_horizon=0.0, batch_horizon=0.0,
                          micro_tokens=32768 if PEAK == 312e12 else pcfg.micro_tokens)
mb = min(cfg.micro_seqs, mine)
print(f"lr {lr:.3g} = {args.lr_factor:g} x the pretraining run's {peak:.3g} (at {pcfg.batch_seqs} rows) x ({args.rows} / "
      f"{pcfg.batch_seqs}) ** {pcfg.batch_horizon:g} x ({total} / {args.steps_ref}) ** {pcfg.steps_horizon:g}; warmup "
      f"{cfg.warmup_steps}, last {cfg.decay_frac:.0%} to zero; bias_rate {cfg.bias_rate:g}; micro-batches of {mb} rows", flush=True)

model = FastModel(cfg, device=dev, seed=args.seed, params={k: v for k, v in state["master"].items()})
model.bias.copy_(state["bias"])
model.refresh_derived()
del state
SHARD = WORLD > 1
opt = Optimizer(model, cfg, own=parallel.own_layers(cfg) if SHARD else None)
model.track_gate_stats = False
if WORLD > 1:
    parallel.init()
    parallel.sync(model, opt, everything=True)
print(f"model loaded ({time.perf_counter() - t0:.0f} s since start), static memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)


def batch(tok, tr, st, r0, n):
    """Rows r0 .. r0 + n: inputs, targets, the trained targets (flat), the document information (FastModel.docs)."""
    t = torch.from_numpy(tok[r0:r0 + n].astype(np.int64)).to(dev, non_blocking=True)
    m = torch.from_numpy(tr[r0:r0 + n, 1:]).to(dev).bool().reshape(-1)
    s = torch.from_numpy(np.ascontiguousarray(st[r0:r0 + n])).to(dev).reshape(-1)
    pos = torch.nonzero(s).flatten().to(torch.int32) * 16
    cu = torch.cat([pos, torch.tensor([n * T], dtype=torch.int32, device=dev)])
    assert int(pos[0]) == 0, "a row must begin with a document"
    return t[:, :-1], t[:, 1:], m, dict(rs=s, cu=cu, maxlen=int((cu[1:] - cu[:-1]).max()))


# ---- the pretraining corpus's held-out sets (as scripts/train.py)
spec = json.load(open(os.path.join(args.corpus, "tokenizer.json")))
corpus = json.load(open(os.path.join(args.corpus, "stats.json")))
nbytes = [len(__import__("base64").b64decode(t)) for t in spec["tokens"]]
tok_bytes = torch.zeros(cfg.vocab, dtype=torch.int64, device=dev)
tok_bytes[:len(nbytes)] = torch.tensor(nbytes, device=dev)
held_sets = {}                                          # name: (inputs, targets), rows of T; target -1: padding
h = torch.from_numpy(np.fromfile(os.path.join(args.corpus, "val_tokens.bin"), dtype="<u2").astype(np.int64).reshape(-1, T + 1))
held_sets[corpus["held_out_first"]] = (h[:, :-1], h[:, 1:])
for name in corpus.get("held_out_sets", []):
    tk = np.fromfile(os.path.join(args.corpus, f"val_{name}_tokens.bin"), dtype="<u2").astype(np.int64)
    hs, hl, hp = pack_all(*sequences(np.load(os.path.join(args.corpus, f"val_{name}_offsets.npy")), T), T)
    X, Y = np.zeros((len(hp) - 1, T), np.int64), np.full((len(hp) - 1, T), -1, np.int64)
    for r in range(len(hp) - 1):
        p = 0
        for s, l in zip(hs[hp[r]:hp[r + 1]], hl[hp[r]:hp[r + 1]]):
            if s >= 0:
                X[r, p:p + l], Y[r, p:p + l] = tk[s:s + l], tk[s + 1:s + l + 1]
            p += l
    held_sets[name] = (torch.from_numpy(X), torch.from_numpy(Y))


def corpus_loss(X, Y):
    nb = torch.zeros((), dtype=torch.int64, device=dev)
    for r0 in range(0, len(X), mb):
        x, y = X[r0:r0 + mb].to(dev), Y[r0:r0 + mb].to(dev)
        m = y >= 0
        y = y.clamp(min=0)
        model.forward_backward(x, y, backward=False, mask=m.reshape(-1))
        nb += (tok_bytes[y.reshape(-1)] * m.reshape(-1)).sum()
    loss, n = float(model.loss_sum.item()), model.n_tokens
    model.zero_grad(skip=("w_gu", "w_d"))
    return loss / n, loss / (math.log(2) * int(nb.item())), n


def conv_loss(name):
    d = D[name]
    for r0 in range(0, len(d["tokens"]), mb):
        x, y, m, dc = batch(d["tokens"], d["trained"], d["starts"], r0, min(mb, len(d["tokens"]) - r0))
        model.docs = dc
        model.forward_backward(x, y, backward=False, mask=m)
        model.docs = None
    loss, n = float(model.loss_sum.item()), model.n_tokens
    model.zero_grad(skip=("w_gu", "w_d"))
    return loss / n, n


def evaluate(done):
    ts = time.perf_counter()
    sets = {k[4:]: conv_loss(k) for k in VALS}
    main = {k: sets[k] for k in ("mwdf", "kimi")}              # the conversation loss: mwdf + Kimi (as SFT v1 / v2)
    got = {name: corpus_loss(X, Y) for name, (X, Y) in held_sets.items()}
    w = corpus["held_out_weights"]
    rec = dict(step=done, sft_val_loss=sum(v[0] * v[1] for v in main.values()) / sum(v[1] for v in main.values()),
               sft_sets={k: v[0] for k, v in sets.items()}, sft_val_tokens=sum(v[1] for v in main.values()),
               pre_val_loss=sum(w[k]["tokens"] * v[0] for k, v in got.items()),
               pre_val_bpb=sum(w[k]["bytes"] * v[1] for k, v in got.items()), pre_sets={k: v[1] for k, v in got.items()},
               seconds=time.perf_counter() - ts)
    print(f"held out after step {done}: conversations {rec['sft_val_loss']:.4f} nats per trained token (mwdf {sets['mwdf'][0]:.4f}, "
          f"kimi {sets['kimi'][0]:.4f}" + "".join(f"; {k} {v[0]:.4f}" for k, v in sets.items() if k not in main) + f") | pretraining corpus {rec['pre_val_bpb']:.4f} bits per byte ("
          + ", ".join(f"{k} {v:.4f}" for k, v in rec["pre_sets"].items()) + f") | {rec['seconds']:.0f} s", flush=True)
    return rec


# ---- samples: the fast model's forward over the whole sequence for every new token, all completions at once
tok = S.Tokenizer(spec)
EOS, EOT = tok.eos, tok.special["<end_of_turn>"]
prompt_ids = [tok.encode(p) for p in PROMPTS]
noise = [S.gumbel(1000 + i, args.new_tokens, cfg.vocab) for i in range(len(PROMPTS))]     # (host memory)


def last_logits(tokens, pos):
    B, Tn = tokens.shape
    sb, nsub = cfg.block_sublayers, 2 * cfg.n_virtual
    model._alloc(B, Tn)
    tr = model.trunk
    K.emb_rms(model.work["wte"], tokens.reshape(-1), tr[model.slot_b[0]], cfg.norm_eps)
    for sub in range(nsub):
        v, is_moe = sub // 2, sub % 2 == 1
        l = model.sched[v]
        n, j = sub // sb + 1, sub % sb + 1
        u = tr[model.slot_u[sub]]
        model._mix_fwd(sub, u)
        out = tr[model.slot_p[(n, j)]]
        add = tr[model.slot_p[(n, j - 1)]] if j > 1 else None
        if is_moe:
            model._moe_fwd(l, u, out, add)
        elif cfg.is_kda(l):
            model._kda_fwd(l, u, B, Tn, out, add)
        else:
            model._attn_fwd(l, u, B, Tn, out, add, model.gvi[v])
    x = tr[model.slot_u[nsub]]
    model._mix_fwd(nsub, x)
    hh = x[torch.arange(B, device=dev) * Tn + pos]
    return hh.float() @ model.work["lm_head"].float().t()


@torch.no_grad()
def samples(done):
    ts = time.perf_counter()
    seqs = [list(p) for p in prompt_ids]                          # one sampled completion per prompt (no greedy: 1 Dec)
    new = [[] for _ in seqs]
    live = list(range(len(seqs)))
    for i in range(args.new_tokens):
        Tn = -(-max(len(seqs[r]) for r in live) // 64) * 64
        x = torch.full((len(live), Tn), EOS, dtype=torch.long)
        for k, r in enumerate(live):
            x[k, :len(seqs[r])] = torch.tensor(seqs[r])
        pos = torch.tensor([len(seqs[r]) - 1 for r in live], device=dev)
        lg = last_logits(x.to(dev), pos)
        nxt = []
        for k, r in enumerate(live):
            nxt.append((lg[k] / S.TEMPERATURE + noise[r][i].to(dev)).argmax())
        nxt = torch.stack(nxt).tolist()
        still = []
        for r, t in zip(live, nxt):
            if t != EOS:
                seqs[r].append(t); new[r].append(t)
            if t not in (EOS, EOT):
                still.append(r)
        live = still
        if not live:
            break
    model.counts.zero_()
    out = [dict(sampled=tok.decode(new[i])) for i in range(len(PROMPTS))]
    dt = time.perf_counter() - ts
    print(f"samples after step {done} ({dt:.0f} s):", flush=True)
    for p, o in zip(PROMPTS, out):
        print(f"  >> {p[-70:]!r}\n     sampled: {o['sampled'][:300]!r}", flush=True)
    return dict(step=done, seconds=dt, out=out)


logf = open(args.log, "a") if args.log and not RANK else None
def write(rec):
    if logf:
        logf.write(json.dumps(rec) + "\n"); logf.flush()


save_at = {max(1, round(float(f) * total)) for f in args.save_at.split(",") if f}
write(dict(sft=dict(ckpt=args.ckpt, data=args.data, data_stats=stats, lr=lr, lr_factor=args.lr_factor, peak_pretrain=peak,
                    rows=args.rows, gpus=WORLD, total_steps=total, warmup=cfg.warmup_steps, decay_frac=cfg.decay_frac,
                    save_at=sorted(save_at), prompts=PROMPTS, new_tokens=args.new_tokens, temperature=S.TEMPERATURE)))


def measure(done):
    if RANK:
        return
    write(dict(eval=evaluate(done)))
    write(dict(sample=samples(done)))


def save(done):
    if RANK or not args.ckpt_dir:
        return
    os.makedirs(args.ckpt_dir, exist_ok=True)
    path = os.path.join(args.ckpt_dir, f"sft_step_{done}.pt")
    torch.save(dict(master=model.master, bias=model.bias, config=cfg.to_json(), sft=dict(lr=lr, steps=done, total=total, data=args.data)),
               path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"saved {path}", flush=True)


measure(0)
n_act = cfg.flop_params()
stop = min(total, args.stop_after or total)
sizes = [mb] * (mine // mb) + ([mine % mb] if mine % mb else [])
times = []
for step in range(stop):
    torch.cuda.synchronize()
    ta = time.perf_counter()
    r_step = step * args.rows
    n_trained = int(train_tr[r_step:r_step + args.rows, 1:].sum())      # the whole step's (every process the same)
    r0 = r_step + RANK * mine
    for micro, n in enumerate(sizes):
        if SHARD and micro == len(sizes) - 1:          # the last micro-batch: each layer's sum starts once it is through
            model.layer_done = lambda l: parallel.reduce_layer(model, l)
        x, y, m, dc = batch(train_tok, train_tr, train_st, r0, n)
        model.docs = dc
        model.forward_backward(x, y, n_trained, mask=m)
        model.docs = None
        r0 += n
    model.layer_done = None
    torch.cuda.synchronize()
    tb = time.perf_counter()
    if WORLD > 1:
        z = torch.zeros((), dtype=torch.int64, device=dev)
        parallel.finish_step(model, z) if SHARD else parallel.sum_step(model, z)
    st = opt.step()
    if SHARD:
        parallel.gather(model)
        model.refresh_derived()
    if WORLD > 1 and ((step + 1) % 100 == 0 or step + 1 == stop):
        apart = parallel.check(model, opt)
        if apart:
            print(f"after step {step + 1}: the GPUs' copies differed in " + ", ".join(f"{k} ({v:.0e})" for k, v in apart)
                  + "; all took those of GPU 0", flush=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - ta
    times.append(dt)
    tps = args.rows * T / dt
    rec = dict(step=step, loss=st["loss"], lr=st["lr"], sec=dt, fwdbwd=tb - ta, opt=dt - (tb - ta), trained_tokens=n_trained,
               tok_s=tps, mfu=6 * n_act * tps / (PEAK * WORLD), load_max=max(st["load_max_over_mean"]),
               load_max_per_layer=st["load_max_over_mean"], below10=max(st["load_frac_below_10pct"]), idle=st["idle_experts"],
               qk=st["qk_temp_max"], bias_abs_max=float(model.bias[:, cfg.always_on:].abs().max().item()),
               mem=torch.cuda.max_memory_allocated() / 1e9)
    write(rec)
    print(f"step {step:4d} loss {st['loss']:.4f} lr {st['lr']:.2e} | {1e3 * dt:7.1f} ms (fwd/bwd {1e3 * (tb - ta):7.1f}) | "
          f"{tps / 1e3:5.1f}k tok/s MFU {100 * rec['mfu']:.1f}% | load max/mean {rec['load_max']:.2f} <10% {rec['below10']:.3f} "
          f"idle {rec['idle']} | qk<= {rec['qk']:.1f} | mem {rec['mem']:.1f} GB", flush=True)
    if not math.isfinite(st["loss"]):
        sys.exit("the loss is not finite")
    done = step + 1
    if done in save_at:
        save(done)
    if done % args.eval_every == 0 or done == stop:
        measure(done)

if RANK:
    parallel.close()
    sys.exit(0)
steady = times[args.warm:] or times
dt = sum(steady) / len(steady)
tps = args.rows * T / dt
tf = float(train_tr.mean())
summary = dict(steps=stop, ms_per_step=1e3 * dt, tok_s=tps, mfu=6 * n_act * tps / (PEAK * WORLD), gpus=WORLD,
               mfu_trained_tokens=6 * n_act * tps * tf / (PEAK * WORLD),
               mfu_with_unembedding=6 * (n_act + cfg.vocab * cfg.d_model) * tps / (PEAK * WORLD))
print(f"\nsteady state: {1e3 * dt:.0f} ms per step, {tps / 1e3:.1f}k tokens/s; MFU {100 * summary['mfu']:.1f}%"
      + (" per GPU" if WORLD > 1 else "") + f" (counting the unembedding {100 * summary['mfu_with_unembedding']:.1f}%; only the "
      f"trained tokens {100 * summary['mfu_trained_tokens']:.1f}%)", flush=True)
write(dict(summary=summary))
if WORLD > 1:
    parallel.close()
