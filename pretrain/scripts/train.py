"""Train the MoE model on a corpus (README, "The corpus").

  python3 scripts/train.py --config configs/main.json [--log F] [key=value ...]      a run of the config's total_steps
  python3 scripts/train.py --config configs/main.json --stop_after 20 --profile     throughput and a time breakdown

scripts/launch.py starts the runs that go on the page; this is what it runs, through scripts/run.sh, on every machine.
"""
import argparse, base64, hashlib, json, math, os, sys, time
JOB_T0 = float(os.environ.get("JOB_T0") or time.time())   # start of the Slurm job script
from src import parallel
RANK, WORLD = parallel.start()      # --gpus N: this is one of N processes with a GPU each (src/parallel.py)
if RANK:
    sys.stdout = open(os.devnull, "w")      # process 0 reports
import numpy as np
import torch
from src.config import N_SAMPLES, data_dir, data_tag, from_file, from_overrides
from src.fast_model import FastModel
from src.optim import Optimizer

PEAK = {8: 312e12}.get(torch.cuda.get_device_capability()[0], 989.4e12)   # dense bf16 peak, FLOP/s: A100, else H100 / H200

ap = argparse.ArgumentParser()
ap.add_argument("--stop_after", type=int, default=None, help="end this process after this many steps of the run (tests; a run that a later job continues from its checkpoint)")
ap.add_argument("--warm", type=int, default=3, help="steps excluded from the throughput average")
ap.add_argument("--data", default=data_dir(),
                help="corpus folder: train_tokens.bin, train_offsets.npy, val_tokens.bin, tokenizer.json, stats.json (scripts/mix2_build.py); an SFT corpus also train_trained.bin (scripts/sft_build.py: the loss only on its trained tokens)")
ap.add_argument("--profile", action="store_true")
ap.add_argument("--attn", default=None, help="fa4 or sdpa (default: what the GPU has kernels for, see src/fast_model.py)")
ap.add_argument("--set", action="append", default=[], help="model attribute overrides, e.g. --set kern=triton")
ap.add_argument("--out", default=None, help="write a JSON summary here")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpus", type=int, default=1, help="data parallelism: this many GPUs of the job's node, each with a process that runs "
                                                    "an equal share of every step's rows (src/parallel.py)")
ap.add_argument("--shard", type=int, default=1, help="with several GPUs: every layer's Muon matrices are stepped by one "
                                                     "GPU and their gradient summed into it during the backward (1, the default) "
                                                     "or every GPU sums and steps everything (0); 2: as 1, and the experts' fp32 weights and momentum are kept by "
                                                     "their owner only. 3: as 2, stream expert gradients to the owner after every pass")
ap.add_argument("--log", default=None, help="append one JSON record per step here")
ap.add_argument("--eval_n", type=int, default=1, help="held-out loss at this many evenly spaced points of the run, the last one at its end (0: never; 1: at the end only)")
ap.add_argument("--ckpt_n", type=int, default=0, help="checkpoints at this many evenly spaced points of the run, the last one at its end (0: none); they go to --ckpt_dir as step_<steps done>.pt")
ap.add_argument("--ckpt_dir", default=None)
ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in --ckpt_dir")
ap.add_argument("--data_start", type=int, default=0, help="the step at which this corpus begins: a run continued on other data "
                "(the cooldown of 8 Dec 2026). Its rows are counted from there, eval_n / ckpt_n / sample_n points are spread "
                "over the steps from there, and a checkpoint of exactly that step may come from the earlier data")
ap.add_argument("--eval_at_start", action="store_true", help="with --data_start: the held-out loss before the first step on this corpus "
                "(logged as point 0)")
ap.add_argument("--minutes", type=float, default=0, help="stop cleanly after this much wall time")
ap.add_argument("--phase_continues", action="store_true", help="the run goes on in another phase after --stop_after (scripts/run23/phase.py): no final record at the stop")
ap.add_argument("--ckpt_keep", type=int, default=0, help="after each checkpoint keep only the newest this many step_*.pt of --ckpt_dir "
                                                      "(and those of --ckpt_protect); 0: keep all")
ap.add_argument("--ckpt_protect", default="", help="with --ckpt_keep: steps whose checkpoints are never removed, e.g. 37260,42790")
ap.add_argument("--job_minutes", type=float, default=0, help="stop cleanly (with a checkpoint, if --ckpt_dir) once this much time has passed since "
                                                         "the start of the job script (JOB_T0): a run split into jobs of a fixed time limit, each with --resume")
ap.add_argument("--diag", default="", help="comma-separated steps at which to print the diagnostics of src/diag.py")
ap.add_argument("--track_every", type=int, default=25, help="with --log: every this many steps (and at the last one) write a 'mix' record: the logits and weights of every block attention residual and the attention scale of every head (0: never)")
ap.add_argument("--sample_n", type=int, default=0, help="write completions of the visualization samples at this many evenly spaced points of the run, the last one at its end")
for i in range(1, N_SAMPLES + 1):
    ap.add_argument(f"--visualization_sample{i}", default="", help="a prompt to complete (empty: none)")
ap.add_argument("--config", default=None, help="JSON file with the free settings (configs/main.json): a packed run; command-line values win")
ap.add_argument("overrides", nargs="*")
args = ap.parse_args()

try:
    if args.config:
        cfg, run = from_file(json.load(open(args.config)), args.overrides)
        ap.set_defaults(**run)
        args = ap.parse_args()
    else:
        cfg = from_overrides(args.overrides)
except ValueError as ex:
    sys.exit(f"config: {ex}")
# <ckpt_dir>/run_overrides.json: run values changed for the later jobs of a run split into jobs (their command lines are
# fixed in the queue); only the samples: {"sample_n": 17} and visualization_sample<i>
over = os.path.join(args.ckpt_dir, "run_overrides.json") if args.ckpt_dir else ""
if over and os.path.exists(over):
    for k, v in json.load(open(over)).items():
        if k != "sample_n" and not k.startswith("visualization_sample"):
            sys.exit(f"{over}: {k} cannot be changed there (only sample_n and visualization_sample<i>)")
        setattr(args, k, v)
    print(f"run values from {over}: {json.load(open(over))}", flush=True)
corpus = json.load(open(os.path.join(args.data, "stats.json")))     # the corpus says which row length and vocabulary it is built for
wrong = [f"{k}={corpus[c]} (this run has {getattr(cfg, k)})" for k, c in (("ctx", "row_tokens"), ("vocab", "vocab")) if getattr(cfg, k) != corpus[c]]
if wrong:
    sys.exit(f"the corpus {args.data} needs " + " and ".join(wrong) + ": give them on the command line")
dev = "cuda"
torch.manual_seed(args.seed)
T, B, mb = cfg.ctx, cfg.batch_seqs, cfg.micro_seqs
if B % WORLD:
    sys.exit(f"--gpus {WORLD}: batch_seqs ({B}) must be a multiple of it")
mine = B // WORLD                   # the rows of a step that this process runs
n_step_tokens = B * T
print(f"config: L={cfg.n_layer} d={cfg.d_model} E={cfg.n_expert} top{cfg.top_k} ({cfg.always_on} always on) V={cfg.vocab} "
      f"emb std {cfg.emb_std:g} ctx={T} | "
      f"step = {B} x {T} = {n_step_tokens} tokens in micro-batches of {mb} seqs"
      + (f", {mine} rows on each of {WORLD} GPUs" if WORLD > 1 else "") + " | "
      f"active {cfg.active_params()/1e6:.1f}M total {cfg.total_params()/1e6:.1f}M"
      + (f", {cfg.loops} passes of layers {cfg.loop_span[0] + 1}-{cfg.loop_span[1]}: {cfg.n_virtual} layer passes, "
         f"{cfg.flop_params()/1e6:.1f}M active per token as computed" if cfg.loops > 1 else ""), flush=True)
print(f"lr {cfg.lr:g}, knobs: " + ", ".join(f"{k[3:-5]} {v:g}" for k, v in json.loads(cfg.to_json()).items() if k.endswith("_knob")), flush=True)


def say_lr():
    """One line with the lr this run's length and batch size give (steps_horizon, batch_horizon)."""
    if cfg.lr_scale() != 1:
        n, r = cfg.lr_steps or cfg.total_steps, cfg.lr_rows or cfg.batch_seqs     # (a cooldown keeps its run's peak: lr_steps, lr_rows)
        print(f"lr for {n} steps of {r} rows: {cfg.lr * cfg.lr_scale():.4g} = {cfg.lr:g} * ({n} / "
              f"{cfg.steps_ref}) ^ {cfg.steps_horizon:g} * ({r} / {cfg.batch_ref}) ^ {cfg.batch_horizon:g}"
              + (f"; from step {cfg.decay_start} it falls linearly from {cfg.lr_start:g} to {cfg.lr_floor:g} of that at step {cfg.total_steps}" if cfg.decay_start else ""), flush=True)


say_lr()

HOST_ABOVE = 8e9           # bytes: a token file larger than this stays in host memory


class HostTokens:
    """Token ids in host memory. Indexing with a GPU index tensor gathers on the CPU and returns the result on the GPU,
    like the GPU tensor it stands in for."""
    def __init__(self, tokens, device):
        self.tokens, self.device, self.shape = tokens, device, tokens.shape

    def __getitem__(self, idx):
        return self.tokens[idx.to("cpu")].to(self.device)


# ---- the corpus: training documents, packed into rows by src/packing.py, and held-out rows
from src.packing import sequences, pack_passes, pack_all
arr = np.fromfile(os.path.join(args.data, "train_tokens.bin"), dtype="<u2")
offsets = np.load(os.path.join(args.data, "train_offsets.npy"))
held = np.fromfile(os.path.join(args.data, "val_tokens.bin"), dtype="<u2")
held_docs = os.path.exists(os.path.join(args.data, "val_offsets.npy"))      # the first held-out set as documents (7 Dec 2026)
assert offsets[-1] == arr.size, "train_offsets.npy does not belong to train_tokens.bin"
assert held.size and (held_docs or held.size % (T + 1) == 0), f"val_tokens.bin must hold sequences of {T + 1} tokens (or have val_offsets.npy)"
assert max(int(arr.max()), int(held.max())) < cfg.vocab, "the data has ids beyond the vocabulary"
data = torch.from_numpy(arr.view(np.int16))
SFT = os.path.exists(os.path.join(args.data, "train_trained.bin"))     # (an SFT corpus, below: in host memory too; on the
                                         # GPU its 3 GB ran a GH200 out of memory after a resume, 9 Dec 2026)
if arr.nbytes <= HOST_ABOVE and not SFT:
    data = data.to(dev)
else:                                                    # too large to sit on the GPU next to the model
    data = HostTokens(data, dev)
# an SFT corpus (scripts/sft_build.py): one byte per token, 1 if it is a trained target; only those count in the loss
# (and in the held-out sets that have val_<name>_trained.bin)
def load_trained(path, n):
    if not os.path.exists(path):
        return None
    t = np.fromfile(path, dtype=np.uint8)
    assert t.size == n, f"{path} does not belong to its token file"
    t = torch.from_numpy(t)
    return HostTokens(t, dev) if isinstance(data, HostTokens) else t.to(dev)


trained = load_trained(os.path.join(args.data, "train_trained.bin"), arr.size)
spec = json.load(open(os.path.join(args.data, "tokenizer.json")))
nbytes = [len(base64.b64decode(t)) for t in spec["tokens"]]
tok_bytes = torch.zeros(cfg.vocab, dtype=torch.int64, device=dev)           # end-of-text: 0 bytes
tok_bytes[:len(nbytes)] = torch.tensor(nbytes, device=dev)
# the rows of the whole run (also when this process stops early); beyond one pass over the data come further passes,
# each newly shuffled
train_rows = (cfg.total_steps - args.data_start) * B + B
t_pack = time.perf_counter()


def r16(lengths):
    """doc_mask: every sequence takes a multiple of 16 tokens of its row (FastModel.docs: documents begin at 16-token chunks)."""
    return (lengths + 15) // 16 * 16 if cfg.doc_mask else lengths


def unpad(tab, starts, lengths):
    """doc_mask: segment tables packed with r16 lengths -> each sequence's real length and, after it, a padding segment
    for the rest of its 16-token chunk. Adds "doc": the segments that begin a document (a chunk-aligned start)."""
    seg_start, seg_len, row_ptr = tab[:3]
    if not cfg.doc_mask:
        return tab
    real = seg_start >= 0
    rl = seg_len.copy()
    rl[real] = lengths[np.searchsorted(starts, seg_start[real])]
    pad = seg_len - rl
    rep = 1 + (pad > 0)
    ns, nl = np.repeat(seg_start, rep), np.repeat(rl, rep)
    second = (np.cumsum(rep) - 1)[rep == 2]
    ns[second], nl[second] = -1, pad[rep == 2]
    doc = np.ones(len(ns), dtype=bool)
    doc[second] = False
    return (ns, nl, np.concatenate([[0], np.cumsum(rep)])[row_ptr], doc) + tuple(tab[3:])


def table(tab, data, **kw):
    d = dict(data=data, start=torch.from_numpy(tab[0]).to(dev), len=torch.from_numpy(tab[1]).to(dev), ptr=tab[2], rows=len(tab[2]) - 1, **kw)
    if cfg.doc_mask:
        d["doc"] = torch.from_numpy(tab[3]).to(dev)
    return d


# train_repeats.npy (optional, one per document): a pass over the corpus holds a document that many times, each copy in
# its own part of the pass (src/packing.py spread_order; 23 Dec 2026: articles 3, raw 4, code/maths, Kimi, agentic 2)
rep_file = os.path.join(args.data, "train_repeats.npy")
if os.path.exists(rep_file):
    doc_rep = np.load(rep_file)
    assert len(doc_rep) == len(offsets) - 1, "train_repeats.npy does not belong to train_offsets.npy"
    starts, lengths, seq_rep = sequences(offsets, T, doc_rep)
else:
    (starts, lengths), seq_rep = sequences(offsets, T), None


def packed_tables():
    """pack_passes for this run, kept in <data>/pack_cache/ (packing tens of millions of sequences takes minutes; every
    job of a split run needs the same tables)."""
    key = hashlib.sha1(repr((T, bool(cfg.doc_mask), train_rows, args.seed, int(offsets[-1]), len(offsets),
                             None if seq_rep is None else int(seq_rep.sum()))).encode()).hexdigest()[:16]
    path = os.path.join(args.data, "pack_cache", f"{key}.npz")
    try:
        z = np.load(path)
        return z["s"], z["l"], z["p"], [int(v) for v in z["passes"]]
    except (OSError, KeyError, ValueError):
        pass
    tab = pack_passes(starts, r16(lengths), T, train_rows, seed=args.seed, repeats=seq_rep)
    if not RANK:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp.npz"
            np.savez(tmp, s=tab[0], l=tab[1], p=tab[2], passes=np.asarray(tab[3], dtype=np.int64))
            os.replace(tmp, path)
        except OSError as ex:
            print("could not keep the packing:", ex, flush=True)
    return tab


tab = unpad(packed_tables(), starts, lengths)
seg_start, seg_len, row_ptr, passes = tab[0], tab[1], tab[2], tab[-1]
packed = dict(train=table(tab, data, passes=passes, trained=trained))


def pack_held(off_file):
    hs, hl = sequences(np.load(off_file), T)
    return unpad(pack_all(hs, r16(hl), T), hs, hl)


if held_docs:                                            # documents, cut and packed into rows like the training documents
    packed["val"] = table(pack_held(os.path.join(args.data, "val_offsets.npy")), torch.from_numpy(held.view(np.int16)).to(dev))
else:                                                    # every held-out sequence is one full row
    n_held = held.size // (T + 1)
    packed["val"] = dict(data=torch.from_numpy(held.view(np.int16)).to(dev), start=torch.arange(n_held, device=dev) * (T + 1),
                         len=torch.full((n_held,), T, device=dev), ptr=np.arange(n_held + 1), rows=n_held)
n_held = packed["val"]["rows"]
# further held-out sets (a corpus of several sources: scripts/mix2_build.py): whole documents, cut and packed into rows
# like the training documents; val stays the headline
for name in corpus.get("held_out_sets", []):
    tk = np.fromfile(os.path.join(args.data, f"val_{name}_tokens.bin"), dtype="<u2")
    assert int(tk.max()) < cfg.vocab, f"val_{name}_tokens.bin has ids beyond the vocabulary"
    packed["val_" + name] = table(pack_held(os.path.join(args.data, f"val_{name}_offsets.npy")), torch.from_numpy(tk.view(np.int16)).to(dev),
                                  trained=load_trained(os.path.join(args.data, f"val_{name}_trained.bin"), tk.size))
held_sets = [k[4:] for k in packed if k.startswith("val_")]
print(f"data: {arr.size / 1e9:.2f}B training tokens in {len(offsets) - 1} documents ({'host memory' if isinstance(data, HostTokens) else 'on the GPU'}); "
      f"packed {int((seg_start >= 0).sum())} sequences of at most {T} tokens into {len(row_ptr) - 1} rows, "
      f"{100 * int(seg_len[seg_start < 0].sum()) / ((len(row_ptr) - 1) * T):.2f}% padding (masked), {time.perf_counter() - t_pack:.1f} s"
      + (f"; {len(passes)} passes over the data, starting at steps {[args.data_start + int(v) // B for v in np.cumsum([0] + passes[:-1])]}" if len(passes) > 1 else "")
      + (f"; documents masked from each other" if cfg.doc_mask else "")
      + (f"; loss only on the trained tokens ({100 * int((trained.tokens if isinstance(trained, HostTokens) else trained).sum(dtype=torch.int64)) / arr.size:.1f}%)" if trained is not None else "")
      + f" | held out: {n_held} rows" + "".join(f", {k} {packed['val_' + k]['rows']} rows" for k in held_sets), flush=True)
ar_rows = torch.arange(max(mb, B) * T, device=dev)
# the tag of this run's data: written to its step log, its summary and its checkpoints
data_rec = dict(data_tag(args.data), folder=args.data, train_tokens=int(arr.size), train_documents=len(offsets) - 1, val_rows=n_held)
try:
    sums = dict(line.split()[::-1] for line in open(os.path.join(args.data, "SHA256SUMS")) if line.strip())
    data_rec["sha256"] = {k: sums[k] for k in ("train_tokens.bin", "train_offsets.npy", "val_tokens.bin", "train_trained.bin") if k in sums}
except OSError:
    pass


def packed_batch(split, r0, n):
    """Rows r0 .. r0+n of the packed split: inputs, targets, mask of scored positions, bytes of the scored targets."""
    p = packed[split]
    a, b = int(p["ptr"][r0]), int(p["ptr"][r0 + n])
    s, l = p["start"][a:b], p["len"][a:b]
    idx = torch.repeat_interleave(s.clamp(min=0) - (torch.cumsum(l, 0) - l), l) + ar_rows[:n * T]
    mask = torch.repeat_interleave(s >= 0, l)
    if p.get("trained") is not None:                     # an SFT corpus: only the trained targets
        mask &= p["trained"][idx + 1].bool()
    x, y = p["data"][idx].long().view(n, T), p["data"][idx + 1].long().view(n, T)
    if cfg.mtp:                                          # the MTP head: positions whose next position is in the same sequence
        seg = torch.repeat_interleave(torch.arange(len(l), device=l.device), l)
        packed_batch.mtp_valid = torch.zeros_like(mask)
        packed_batch.mtp_valid[:-1] = (seg[1:] == seg[:-1]) & mask[1:] & mask[:-1]
    packed_batch.docs = None
    if cfg.doc_mask:                                     # FastModel.docs: where the documents of these rows begin
        pos = (torch.cumsum(l, 0) - l)[p["doc"][a:b]]
        assert int((pos % 16).sum()) == 0 and int(pos[0]) == 0, "documents must begin at 16-token chunks"
        rs = torch.zeros(n * T // 16, dtype=torch.uint8, device=dev)
        rs[pos // 16] = 1
        cu = torch.cat([pos, torch.tensor([n * T], device=dev)]).to(torch.int32)
        packed_batch.docs = dict(rs=rs, cu=cu, maxlen=int((cu[1:] - cu[:-1]).max()))
    return x, y, mask, (tok_bytes[y.view(-1)] * mask).sum()


def rank_batches(r0, sizes):
    """Gather this rank's packed pretraining rows with one host round trip per index tensor."""
    x, y, mask, nbytes = packed_batch("train", r0, sum(sizes))
    positions = [n * T for n in sizes]
    # A packed sequence never crosses a row boundary. The position just
    # before each split is already excluded from the two-token targets.
    chunks = zip(x.split(sizes), y.split(sizes), mask.split(positions), packed_batch.mtp_valid.split(positions))
    return chunks, nbytes


def trained_targets(split, r0, n):
    """An SFT corpus: the number of trained targets in rows r0 .. r0+n (the step's divisor)."""
    p = packed[split]
    a, b = int(p["ptr"][r0]), int(p["ptr"][r0 + n])
    s, l = p["start"][a:b], p["len"][a:b]
    idx = torch.repeat_interleave(s.clamp(min=0) - (torch.cumsum(l, 0) - l), l) + ar_rows[:n * T]
    return int((torch.repeat_interleave(s >= 0, l) & p["trained"][idx + 1].bool()).sum())


def evaluate(split="val"):
    """Held-out loss with the current weights, over every row of a held-out set. Call only when the accumulators are clean."""
    nb = torch.zeros((), dtype=torch.int64, device=dev)
    for r0 in range(0, packed[split]["rows"], mb):
        x, y, mask, b = packed_batch(split, r0, min(mb, packed[split]["rows"] - r0))
        model.docs = packed_batch.docs
        model.forward_backward(x, y, backward=False, mask=mask)
        model.docs = None
        nb += b
    loss = float(model.loss_sum.item()) / model.n_tokens
    evaluate.bpb = float(model.loss_sum.item()) / (math.log(2) * int(nb.item()))
    evaluate.tokens = model.n_tokens
    model.zero_grad(skip=("w_gu", "w_d"))        # forward-only: the big accumulators were not touched
    return loss


def save_checkpoint(done, full=(None, None)):
    """<ckpt_dir>/step_<steps done>.pt. The time it takes is kept off the run's clock."""
    global off_clock
    torch.cuda.synchronize()
    ts = time.perf_counter()
    path = os.path.join(args.ckpt_dir, f"step_{done}.pt")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    fm, fmom = full                                      # expert sharding: the experts' whole weights and momentum (parallel.expert_full)
    state = dict(master={**model.master, **(fm or {})}, bias=model.bias, mom={**opt.mom, **(fmom or {})}, adam=opt.adam, step=opt.step_idx, data=data_rec,
                 idle_skips=opt.idle_skips, config=cfg.to_json(), rng=torch.cuda.get_rng_state(dev).cpu())
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    off_clock += time.perf_counter() - ts
    print(f"checkpoint after step {done}: {path} ({os.path.getsize(path) / 1e9:.1f} GB, {time.perf_counter() - ts:.0f} s)", flush=True)
    if args.ckpt_keep:                                   # the newest few (and the protected ones) stay
        keep = {int(v) for v in args.ckpt_protect.split(",") if v.strip()}
        have = sorted(int(f[5:-3]) for f in os.listdir(args.ckpt_dir) if f.startswith("step_") and f.endswith(".pt") and f[5:-3].isdigit())
        for st in have[:-args.ckpt_keep]:
            f = os.path.join(args.ckpt_dir, f"step_{st}.pt")
            if st not in keep and st < done and os.stat(f).st_nlink == 1:     # (never a file hard-linked from another run's folder)
                os.remove(f)
                print(f"removed the older checkpoint step_{st}.pt (--ckpt_keep {args.ckpt_keep})", flush=True)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    was = state["data"]                                  # a checkpoint continues on the data it was trained on, or not at all
    if any(was.get(k) != data_rec.get(k) for k in ("train", "val", "sha256")):
        if not args.data_start or state["step"] != args.data_start:      # (unless it is where this corpus begins)
            sys.exit(f"checkpoint {path} was trained on other data: {was.get('train')} (held out: {was.get('val')})"
                     + (f"; only a checkpoint of step {args.data_start} (--data_start) may be" if args.data_start else ""))
        print(f"checkpoint {path} (step {state['step']}) was trained on {was.get('train')}: this run continues it on {data_rec['train']}", flush=True)
    for k, v in state["master"].items():
        model.master[k].copy_(v)
    model.bias.copy_(state["bias"])
    for k, v in state["mom"].items():
        opt.mom[k].copy_(v)
    for k, (a, b) in state["adam"].items():
        opt.adam[k][0].copy_(a); opt.adam[k][1].copy_(b)
    opt.step_idx, opt.idle_skips = state["step"], state["idle_skips"]
    torch.cuda.set_rng_state(state["rng"].cpu(), dev)
    model.refresh_derived()
    return state["step"]


if args.ckpt_keep and not os.path.exists(os.path.join(args.ckpt_dir or "", ".rotate_ok")):
    sys.exit("--ckpt_keep removes older checkpoints: only in a folder made for that (a file .rotate_ok in --ckpt_dir, written "
             "by scripts/run23/launch_run.py for a new run's own folder)")
t0 = time.perf_counter()
if cfg.fast20:
    from src.fast20 import Fast20Model
    if args.shard == 3:
        raise ValueError("fast20 uses full gradient accumulators. Use --shard 2 on Olivia.")
    model = Fast20Model(cfg, device=dev, seed=args.seed, attn_backend=args.attn)
else:
    model = FastModel(cfg, device=dev, seed=args.seed, attn_backend=args.attn)
SHARD = WORLD > 1 and bool(args.shard)
opt = Optimizer(model, cfg, own=parallel.own_layers(cfg) if SHARD else None)
model.profile = opt.profile = args.profile
for kv in args.set:
    k, v = kv.split("=")
    cur = getattr(model, k)
    setattr(model, k, (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v))
    print("model", k, "=", getattr(model, k))
torch.cuda.synchronize()
print(f"init {time.perf_counter()-t0:.1f}s, static memory {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

sizes = [mb] * (mine // mb) + ([mine % mb] if mine % mb else [])
import subprocess, tempfile
smi_log = smi_mark = None
if not RANK:                             # all of the job's GPUs: one line each per sample
    smi_log = tempfile.TemporaryFile("w+")
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw,clocks_event_reasons.sw_power_cap,"
                            "clocks_event_reasons.hw_slowdown,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits",
                            "-lms", "250"], stdout=smi_log, stderr=subprocess.DEVNULL)
times, log = [], []
n_act = cfg.flop_params()               # active parameters per token as computed: a looped layer once per pass (MFU)
unemb = cfg.vocab * cfg.d_model          # one embedding table
start_step = 0
off_clock = 0.0                          # seconds of samples, held-out evaluations and checkpoints: not on the run's clock
if args.resume and args.ckpt_dir and os.path.isdir(args.ckpt_dir):
    saved = [f for f in os.listdir(args.ckpt_dir) if f.startswith("step_") and f.endswith(".pt") and f[5:-3].isdigit()]
    if saved:
        ckpt_path = os.path.join(args.ckpt_dir, max(saved, key=lambda f: int(f[5:-3])))
        start_step = load_checkpoint(ckpt_path)
        print(f"resumed from {ckpt_path} at step {start_step}", flush=True)
        if start_step >= min(cfg.total_steps, args.stop_after or cfg.total_steps):     # a later job of a split run that has nothing left to do
            print(f"nothing to do: the run already reached step {start_step}", flush=True)
            if not RANK:
                smi.terminate()
            sys.exit(0)
if WORLD > 1:
    parallel.init()
    parallel.sync(model, opt, everything=True)      # all start from the weights of process 0
    if SHARD and args.shard in (2, 3):
        parallel.shard_experts(model, opt, stream=args.shard == 3)
        print(f"expert sharding: static memory now {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
logf = open(args.log, "a") if args.log and not RANK else None
if logf:
    logf.write(json.dumps(dict(data=data_rec)) + "\n")
if logf and len(packed["train"]["passes"]) > 1:      # the steps at which a new pass over the training data starts
    logf.write(json.dumps(dict(passes=dict(rows=packed["train"]["passes"],
                                           first_step=[args.data_start + int(v) // B for v in np.cumsum([0] + packed["train"]["passes"][:-1])]))) + "\n")
    logf.flush()

# ---- completions of the visualization samples (src/sample.py); their time is kept out of the run's clock
sampler, sample_seconds, last_eval = None, 0.0, None
if args.sample_n > 0 and not RANK:
    from src import sample as S
    if SFT:      # an SFT corpus: the SFT runs' prompts (src/sft_prompts.py), sampled as scripts/sft.py (9 Dec 2026)
        from src.sft_prompts import PROMPTS as SFT_PROMPTS
        sampler = S.Sampler(spec, SFT_PROMPTS, cfg, sft=True)
    else:
        sampler = S.Sampler(spec, [getattr(args, f"visualization_sample{i}") for i in range(1, N_SAMPLES + 1)], cfg)
    if not sampler.prompts:
        sampler = None
    elif logf:
        logf.write(json.dumps(dict(sample_prompts=dict(numbers=sampler.numbers, prompts=sampler.prompts, new_tokens=S.NEW_TOKENS,
                                                       temperature=S.TEMPERATURE, sft=sampler.sft))) + "\n"); logf.flush()


def points(n):
    """{steps done: k} for n evenly spaced points of the run: the k-th is after k / n of its steps, the last at its end.
    This is how sample_n, eval_n and ckpt_n are meant: 0 never, 1 at the end only, 2 in the middle and at the end."""
    a = args.data_start                  # (a run continued on other data: the steps from there)
    return {a + max(1, round((cfg.total_steps - a) * k / n)): k for k in range(1, n + 1)}


def run_eval(done, k):
    global off_clock, last_eval
    torch.cuda.synchronize()
    ts = time.perf_counter()
    loss = evaluate()
    last_eval = dict(k=k, of=args.eval_n, step=done, val_loss=loss, val_bpb=evaluate.bpb, val_tokens=evaluate.tokens)
    if held_sets:
        # a corpus of several sources: every source has its held-out set (val is the first source's). The headline
        # is the loss of the mix: each source's loss weighted with its share of the training corpus (of its bytes for
        # bits per byte, of its tokens for nats per token); "sets" has the bits per byte of every source
        first = corpus["held_out_first"]
        got = {first: (loss, evaluate.bpb, evaluate.tokens)}
        for name in held_sets:
            got[name] = (evaluate("val_" + name), evaluate.bpb, evaluate.tokens)
        w = corpus["held_out_weights"]
        last_eval.update(val_loss=sum(w[n]["tokens"] * v[0] for n, v in got.items()), val_bpb=sum(w[n]["bytes"] * v[1] for n, v in got.items()),
                         val_tokens=sum(v[2] for v in got.values()), sets={n: v[1] for n, v in got.items()},
                         sets_loss={n: v[0] for n, v in got.items()})      # (nats per target token: trained ones only where masked)
        loss = last_eval["val_loss"]
    torch.cuda.synchronize()
    off_clock += time.perf_counter() - ts
    print(f"held-out loss after step {done} ({k}/{args.eval_n} of the run): {loss:.4f} nats per token, {last_eval['val_bpb']:.4f} bits per byte"
          + "".join(f" | {n} {v:.4f}" for n, v in last_eval.get("sets", {}).items()), flush=True)
    if logf:
        logf.write(json.dumps(dict(eval=last_eval)) + "\n"); logf.flush()


def write_samples(done, k):
    global sample_seconds, off_clock
    torch.cuda.synchronize()
    ts = time.perf_counter()
    try:
        out = sampler.run(model, cfg)
    except torch.cuda.OutOfMemoryError as ex:     # samples are not worth the run: skip this point
        out = None
        print(f"samples after step {done} skipped, out of memory: {str(ex)[:200]}", flush=True)
    if out is None:
        torch.cuda.empty_cache()
        off_clock += time.perf_counter() - ts
        return
    torch.cuda.synchronize()
    dt = time.perf_counter() - ts
    sample_seconds += dt
    off_clock += dt
    print(f"samples after step {done} ({k}/{args.sample_n} of the run), {dt:.1f} s", flush=True)
    for i, o in zip(sampler.numbers, out):
        print((f"  [{i}] greedy:  {o['greedy']!r}\n" if "greedy" in o else f"  [{i}]\n") + f"      sampled: {o['sampled']!r}", flush=True)
    if logf:
        logf.write(json.dumps(dict(sample=dict(k=k, of=args.sample_n, step=done, seconds=dt, out=out))) + "\n"); logf.flush()


t_start = time.perf_counter()
from src import diag as D
diag_steps = {int(v) for v in args.diag.split(",") if v and not RANK}
total = cfg.total_steps                       # the run; this process ends at `stop` (--stop_after, else the whole run)
stop = min(total, args.stop_after or total)
sample_at = points(args.sample_n) if sampler else {}
eval_at = points(args.eval_n) if not RANK else {}
ckpt_at = points(args.ckpt_n) if args.ckpt_dir else {}      # (every process: a sharded run gathers the momentum for it)
step = start_step - 1
if args.eval_at_start and args.data_start and start_step == args.data_start and not RANK:
    run_eval(start_step, 0)
    if sampler and SFT:                  # the SFT runs' samples start at their step 0 (scripts/sft.py)
        write_samples(start_step, 0)
if args.out:
    init_peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
while step + 1 < stop:
    step += 1
    if step == start_step + args.warm:
        model.prof.clear()
        opt.prof.clear()
        if smi_log:
            smi_mark = os.fstat(smi_log.fileno()).st_size
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r0 = (step - args.data_start) * B
    seg = slice(int(packed["train"]["ptr"][r0]), int(packed["train"]["ptr"][r0 + B]))
    step_tokens = B * T - int(packed["train"]["len"][seg][packed["train"]["start"][seg] < 0].sum())
    if trained is not None:              # an SFT corpus: the mean over the step's trained targets
        step_tokens = trained_targets("train", r0, B)
    step_bytes = torch.zeros((), dtype=torch.int64, device=dev)
    r0 += RANK * mine                    # this process's rows of the step
    local_batches = None
    if cfg.fast20 and trained is None:
        local_batches, step_bytes = rank_batches(r0, sizes)
    track_mix = bool(logf and args.track_every and (step % args.track_every == 0 or step + 1 == stop))
    for micro, n in enumerate(sizes):
        model.track_gate_stats = track_mix and micro == len(sizes) - 1
        if SHARD and micro == len(sizes) - 1:          # the last micro-batch: each layer's sum starts once it is through
            model.layer_done = lambda l: parallel.reduce_layer(model, l)
        if local_batches is None:
            x, y, mask, nb = packed_batch("train", r0, n)
            mv = packed_batch.mtp_valid if cfg.mtp else None
        else:
            x, y, mask, mv = next(local_batches)
        model.docs = packed_batch.docs
        model.forward_backward(x, y, step_tokens, mask=mask, mtp_valid=mv)
        model.docs = None
        if local_batches is None:
            step_bytes += nb
        r0 += n
    model.track_gate_stats = False
    model.layer_done = None
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    if WORLD > 1:                        # every process gets the gradient, the counts and the loss of the whole step
        step_bytes = parallel.finish_step(model, step_bytes) if SHARD else parallel.sum_step(model, step_bytes)
        torch.cuda.synchronize()
    t1a = time.perf_counter()
    do_diag = step in diag_steps
    if do_diag:
        dg = dict(step=step, adam_grad=D.adam_grad_stats(model, cfg))
    mix = None
    if track_mix:
        mix = dict(step=step, **D.mix_stats(model, cfg))     # read before the step: the weights these values came from
        if cfg.kda_layers and not bool(torch.isfinite(model.kda_track).all()):
            # (the loss would not show it: the kernels' bf16 stores turn a NaN into 0, and the layer then writes nothing)
            print(f"WARNING step {step}: NaN in a KDA layer's write strengths or decays; that layer is dead from here on", flush=True)
    torch.cuda.synchronize()
    t1b = time.perf_counter()
    mtp_loss = float(model.mtp_loss_sum.item()) / max(1, model.mtp_tokens) if cfg.mtp else None
    st = opt.step()
    if SHARD:                            # every layer's new weights from its owner, then the working copies of all
        parallel.gather(model)
        model.refresh_derived(skip=parallel.derived_skip())
    if WORLD > 1 and ((step + 1) % 100 == 0 or step + 1 == stop):
        apart = parallel.check(model, opt)            # the GPUs' copies of the weights: made equal again where they differ
        if apart:
            print(f"after step {step + 1}: the GPUs' copies differed in " + ", ".join(f"{k} ({v:.0e})" for k, v in apart)
                  + "; all took those of GPU 0", flush=True)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    dt = t2 - t0
    times.append(dt)
    tps = n_step_tokens / dt
    rec = dict(step=step, loss=st["loss"], sec=dt, fwdbwd=t1 - t0, opt=t2 - t1b, tok_s=tps,
               mfu=6 * n_act * tps / (PEAK * WORLD), load_max=max(st["load_max_over_mean"]),
               below10=max(st["load_frac_below_10pct"]), idle=st["idle_experts"], qk=st["qk_temp_max"],
               mem=torch.cuda.max_memory_allocated() / 1e9)        # qk: the largest logit any head can produce
    if cfg.mtp:
        rec["mtp_loss"] = mtp_loss
    if WORLD > 1:
        rec["gpu_sum"] = t1a - t1                                  # summing the gradients over the GPUs
    log.append(rec)
    print(f"step {step:4d} loss {rec['loss']:.4f}" + (f" (mtp {mtp_loss:.4f})" if cfg.mtp else "") + f" | {dt*1e3:7.1f} ms (fwd/bwd {1e3*(t1-t0):7.1f}, "
          + (f"sum over GPUs {1e3*(t1a-t1):5.1f}, " if WORLD > 1 else "") + f"opt {1e3*(t2-t1b):6.1f}) | "
          f"{tps/1e3:6.1f}k tok/s | MFU {100*rec['mfu']:.1f}% | load max/mean {rec['load_max']:.2f} <10% {rec['below10']:.3f} idle {rec['idle']} | "
          f"qk<= {rec['qk']:.1f} | mem {rec['mem']:.1f} GB", flush=True)
    rec.update(t=time.time() - JOB_T0 - off_clock, tokens=step_tokens, total_steps=total)
    rec.update(bytes=int(step_bytes.item()), bpb=st["loss"] * step_tokens / (math.log(2) * int(step_bytes.item())))
    rec.update(lr=st["lr"], load_max_per_layer=st["load_max_over_mean"], below10_per_layer=st["load_frac_below_10pct"],
               qk_mean=st["qk_temp_mean"], qk_min=st["qk_temp_min"],
               bias_abs_max=float(model.bias[:, cfg.always_on:].abs().max().item()))
    if do_diag:
        dg["adam_state"] = D.adam_state_stats(opt, cfg)
        dg["state"] = D.state_stats(model, cfg, *packed_batch("val", 0, mb)[:3])
        print("DIAG " + json.dumps(dg), flush=True)
        if logf:
            logf.write(json.dumps(dict(diag=dg)) + "\n"); logf.flush()
    if logf:
        logf.write(json.dumps(rec) + "\n")
        if mix:
            logf.write(json.dumps(dict(mix=mix)) + "\n")
        logf.flush()
    done = step + 1
    if done in eval_at:
        run_eval(done, eval_at[done])
    if done in sample_at:
        write_samples(done, sample_at[done])
    out_of_time = bool((args.minutes and time.perf_counter() - t_start > 60 * args.minutes)
                       or (args.job_minutes and time.time() - JOB_T0 > 60 * args.job_minutes))
    if WORLD > 1 and (args.minutes or args.job_minutes):
        out_of_time = parallel.agree(out_of_time)     # all stop at the same step
    if out_of_time:
        print(f"time limit reached after step {step}", flush=True)
    # a checkpoint at its points, and when this process ends before the run does (a later job continues from it)
    if args.ckpt_dir and (done in ckpt_at or ((out_of_time or done == stop) and done < total)):
        full = (None, None)
        if SHARD:                        # the momentum of every layer from its owner (all processes take part)
            parallel.gather(model, opt.mom)
            if parallel.expert_shard:
                full = parallel.expert_full(model, opt)
        if not RANK:
            save_checkpoint(done, full)
    if out_of_time:
        break

if args.out:
    # Benchmark only, outside timing. A nonfinite KDA layer can stop writing
    # without making the loss nonfinite. Check every owner's state, including
    # expert shards. A sum propagates nonfinites without tensor-sized temps.
    state = [*model.master.values(), *model.work.values(), *opt.mom.values(),
             *(t for pair in opt.adam.values() for t in pair), model.bias]
    checks = torch.stack([x.sum(dtype=torch.float32) for x in state])
    if not bool(checks.isfinite().all()):
        raise FloatingPointError(f"nonfinite weights or optimizer state on rank {RANK}")
    peaks = torch.tensor([init_peak, torch.cuda.max_memory_allocated() / 1e9], device=dev)
    per_rank = [torch.empty_like(peaks) for _ in range(WORLD)]
    if WORLD > 1:
        torch.distributed.all_gather(per_rank, peaks)
    else:
        per_rank = [peaks]
    init_gb, step_gb = torch.stack(per_rank).T.tolist()
if RANK:                                 # the other processes of a --gpus run end here
    parallel.close()
    sys.exit(0)
smi.terminate()
smi.wait()
try:
    smi_log.seek(smi_mark or 0)
    rows = [r.split(", ") for r in smi_log.read().strip().splitlines() if r.count(",") >= 5]
    clk = [float(r[0]) for r in rows]; pw = [float(r[1]) for r in rows]
    cap = sum(r[2].strip() == "Active" for r in rows) / max(1, len(rows))
    gpu_state = dict(sm_clock_mean=sum(clk) / len(clk), sm_clock_min=min(clk), power_mean=sum(pw) / len(pw),
                     power_max=max(pw), power_cap_active_frac=cap, temp_max=max(float(r[4]) for r in rows),
                     util_mean=sum(float(r[5]) for r in rows) / len(rows), samples=len(rows))
    print("GPU during the steady steps: SM clock mean %.0f MHz (min %.0f, max 1980), power mean %.0f W (max %.0f), "
          "power-cap throttling active in %.0f%% of samples, %.0f C, util %.0f%%" % (
              gpu_state["sm_clock_mean"], gpu_state["sm_clock_min"], gpu_state["power_mean"], gpu_state["power_max"],
              100 * cap, gpu_state["temp_max"], gpu_state["util_mean"]))
except Exception as ex:
    gpu_state = None
    print("no nvidia-smi samples:", ex)
finally:
    smi_log.close()
steady = times[args.warm:] if len(times) > args.warm else times
dt = sum(steady) / len(steady)
tps = n_step_tokens / dt
mfus = {"active": n_act, "active + unembedding": n_act + unemb, "active + both embeddings": n_act + 2 * unemb}
print(f"\nsteady state over {len(steady)} steps: {dt*1e3:.1f} ms/step, {tps/1e3:.1f}k tokens/s, "
      f"fwd/bwd {1e3*np.mean([r['fwdbwd'] for r in log[-len(steady):]]):.1f} ms, "
      + (f"sum over the {WORLD} GPUs {1e3*np.mean([r['gpu_sum'] for r in log[-len(steady):]]):.1f} ms, " if WORLD > 1 else "")
      + f"optimizer {1e3*np.mean([r['opt'] for r in log[-len(steady):]]):.1f} ms")
for name, n in mfus.items():
    print(f"  MFU counting {name:26s} ({n/1e6:6.1f}M): {100*6*n*tps/(PEAK*WORLD):5.1f}%" + (" per GPU" if WORLD > 1 else ""))
if args.profile:
    nst = max(1, len(times) - args.warm)
    tot = sum(model.prof.values())
    print(f"\nprofile of fwd/bwd (synchronised sections; {1e3*tot/nst/len(sizes):.1f} ms per micro-batch in total):")
    for k, v in sorted(model.prof.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {1e3*v/nst/len(sizes):8.2f} ms/micro-batch  {100*v/tot:5.1f}%")
    tot = sum(opt.prof.values())
    print(f"profile of the optimizer step ({1e3*tot/nst:.1f} ms per step):")
    for k, v in sorted(opt.prof.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {1e3*v/nst:8.2f} ms/step  {100*v/tot:5.1f}%")
t_train = time.time() - JOB_T0 - off_clock         # the clock of the run: samples, evaluations and checkpoints are not on it
ev = last_eval if last_eval and last_eval["step"] == total else {}      # the held-out loss at the end of the run, if eval_n asks for it
last = log[-100:]
final = dict(steps=len(log), job_seconds_at_end_of_training=t_train, tokens=sum(r["tokens"] for r in log),
             train_bpb_last100=sum(r["loss"] * r["tokens"] for r in last) / (math.log(2) * sum(r["bytes"] for r in last)),
             train_loss_last100=sum(r["loss"] * r["tokens"] for r in last) / sum(r["tokens"] for r in last),
             val_loss=ev.get("val_loss"), val_bpb=ev.get("val_bpb"), val_tokens=ev.get("val_tokens"),
             **({"val_sets": ev["sets"]} if ev.get("sets") else {}),
             sample_seconds=sample_seconds, off_clock_seconds=off_clock)
if WORLD > 1:
    final.update(gpus=WORLD, gpu_resyncs=parallel.resyncs)      # resyncs: how often the GPUs' weights had to be made equal again
print("final:", json.dumps(final), flush=True)
if logf and step + 1 >= stop and not args.phase_continues:      # not when the job ended early: a later job continues the run (the tracker ends a run at its final record)
    logf.write(json.dumps(dict(final=final)) + "\n"); logf.flush()
if args.out:
    json.dump(dict(final=final, data=data_rec, config=json.loads(cfg.to_json()), steady_ms=dt * 1e3, tok_s=tps, steady_steps=len(steady),
                   n_micro=len(sizes), fwdbwd_ms=1e3 * float(np.mean([r['fwdbwd'] for r in log[-len(steady):]])),
                   opt_ms=1e3 * float(np.mean([r['opt'] for r in log[-len(steady):]])),
                   peak_mem_gb=max(step_gb), init_gb=init_gb, step_gb=step_gb,
                   mfu={k: 6 * n * tps / (PEAK * WORLD) for k, n in mfus.items()}, gpus=WORLD,
                   **({} if logf else {"log": log}),
                   profile=dict(model.prof) if args.profile else None, gpu=gpu_state,
                   opt_profile=dict(opt.prof) if args.profile else None), open(args.out, "w"), indent=1)
if WORLD > 1:
    parallel.close()
