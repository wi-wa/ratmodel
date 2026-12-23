"""Data parallelism for scripts/train.py --gpus N: N processes on one machine, each with one GPU and the whole model.

Every process runs forward and backward on its own rows of a step (the rows are split evenly). The gradient
accumulators, the experts' token counts and the loss are then summed over the processes (sum_step, NCCL), so each
holds the gradient of the whole step and makes the same optimizer step.

The process the job script starts is process 0. It starts the others (start), and it alone reports, evaluates,
samples and writes checkpoints. If one process dies the others end too: a blocked sum would otherwise hold the GPUs
until the job's time limit.

With --shard (the default) the Muon matrices are summed into and stepped by one owner process per layer instead (see
"the sharded optimizer step" below); then all hold the same weights by construction.

check() compares checksums of the weights and the optimizer state every 100 steps and, where they differ, lets all
take those of process 0 (sync). They do differ a little: the summed gradients are bit-identical in every process
(verified), but the optimizer's kernel for the experts' up matrices (kernels._muon_prep) does not repeat exactly, even
twice on one GPU with the same inputs: in a few experts per step, 64 or 128 neighbouring momentum entries of one row
miss that step's gradient. Those experts then get a slightly different update on different GPUs.

Measured, 512 rows per step on 4 GPUs: on Olivia (GH200, NVLink) 0.82 s per step against 2.90 s on one GPU, the sum of
the 5.5 GB of gradients takes 0.04 s; on Modal (H200, 128 rows in one micro-batch per GPU) 0.70 s, the sum 0.07 s.
"""
import datetime, os, subprocess, sys, tempfile, threading, time

RANK, WORLD = 0, 1
resyncs = 0                # how often check() found different weights
_procs = []                # process 0: the others


def _watch(gone):
    """End this process (and those it started) as soon as gone() names a partner that is no longer there."""
    def loop():
        while True:
            time.sleep(2)
            why = gone()
            if why:
                sys.stderr.write(f"--gpus: {why}; process {RANK} stops\n")
                sys.stderr.flush()
                for p in _procs:
                    p.kill()
                os._exit(1)
    threading.Thread(target=loop, daemon=True).start()


def start():
    """Read --gpus N from the command line. With N > 1 the first process starts N - 1 copies of itself, and every
    process gets one of the job's GPUs. Call before anything touches CUDA. Returns (number of this process, N)."""
    global RANK, WORLD
    n = 1
    for i, a in enumerate(sys.argv):
        if a == "--gpus" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
        elif a.startswith("--gpus="):
            n = int(a.partition("=")[2])
    if n <= 1:
        return 0, 1
    WORLD = n
    if "DP_RANK" in os.environ:
        RANK = int(os.environ["DP_RANK"])
        parent = os.getppid()
        _watch(lambda: "process 0 is gone" if os.getppid() != parent else None)
        return RANK, WORLD
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or [str(i) for i in range(n)]
    if len(gpus) < n:                    # (where the variable is not set, the first N GPUs of the machine are taken)
        sys.exit(f"--gpus {n}: this job has {len(gpus)} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')})")
    meet = os.path.join(tempfile.mkdtemp(prefix="moe_gpus_"), "meet")       # where the processes find each other
    for r in range(1, n):
        _procs.append(subprocess.Popen([sys.executable] + sys.argv,
                                       env=dict(os.environ, DP_RANK=str(r), DP_MEET=meet, CUDA_VISIBLE_DEVICES=gpus[r])))
    os.environ.update(CUDA_VISIBLE_DEVICES=gpus[0], DP_MEET=meet)
    _watch(lambda: next((f"process {r} ended with code {p.returncode}" for r, p in enumerate(_procs, 1) if p.poll()), None))
    return 0, n


def init():
    """Join the group of processes (all must call this; it returns when all have)."""
    import torch
    import torch.distributed as dist
    dist.init_process_group("nccl", init_method="file://" + os.environ["DP_MEET"], rank=RANK, world_size=WORLD,
                            timeout=datetime.timedelta(hours=2), device_id=torch.device("cuda:0"))


def sum_step(model, step_bytes):
    """After forward and backward: the gradient accumulators, the expert counts, the loss sum and its token count become
    those of the whole step in every process. Returns the bytes of the step's scored text, summed the same way."""
    import torch
    import torch.distributed as dist
    for v in model.acc.values():
        dist.all_reduce(v)
    dist.all_reduce(model.counts)
    dist.all_reduce(model.loss_sum.view(1))
    n = torch.stack([torch.as_tensor(model.n_tokens, dtype=torch.int64, device=step_bytes.device), step_bytes])
    dist.all_reduce(n)
    model.n_tokens = int(n[0])
    return n[1]


# ---- the sharded optimizer step (--shard, the default with several GPUs; 29 Nov 2026)
# Every layer has one owner process (layers split evenly, in order). The gradient of a layer's Muon matrices (experts,
# attention or KDA projections, W_o, router) is summed into its owner alone (reduce), started as soon as the last
# micro-batch's backward is through the layer (FastModel.layer_done), so it overlaps the rest of the backward. The
# owner steps those matrices (Optimizer own=...); then every owner sends its layers' new fp32 weights to all (gather).
# The Adam parameters, expert counts and loss are summed over all as before and every process steps them. The
# Muon momentum of a layer lives on its owner only (the others hold zeros there; gather_momentum for checkpoints).
MUON_KINDS = ("w_gu", "w_d", "w_o", "router")           # stacked over all layers
_pending, _sent = [], set()

# ---- expert sharding (--shard 2; 22 Dec 2026, for the 20-layer model, whose replicated state does not leave room for
# activations: 12 bytes per parameter, 77 GB of a GH200's 96). The experts' fp32 master weights and their Muon momentum
# live only on the layer's owner (each process keeps the slice of its own layers: master[k] / mom[k] are [own layers,
# ...], index l - expert_off). The owner's step writes the new weights into its fp32 slice and its bf16 working copy
# (kernels.muon_apply); gather then sends the bf16 working copy of every layer from its owner (half the bytes of the
# fp32 one). The gradient accumulators stay whole (every process adds every layer's gradient, as before).
EXPERT = ("w_gu", "w_d")
expert_shard = False


class ExpertStream:
    """One reusable pass buffer. NCCL reads it while we compute dX, mix and the sequence sublayer.
    The next producer waits on the CUDA stream before overwriting it. Only the destination
    adds the reduced contribution to its persistent fp32 accumulator, once per pass.
    """
    def __init__(self, model):
        import torch
        self.slot = {k: torch.empty_like(model.acc[k][0]) for k in EXPERT}
        self.pending = []
        self.model = model

    def acquire(self):
        self.drain()
        return self.slot["w_d"].zero_(), self.slot["w_gu"].zero_()

    def send(self, layer):
        import torch.distributed as dist
        dst = owner(self.model.cfg, layer)
        for k, buf in self.slot.items():
            self.pending.append((dist.reduce(buf, dst=dst, async_op=True), dst, layer, k))

    def drain(self):
        for work, dst, layer, k in self.pending:
            work.wait()
            if RANK == dst:
                self.model.acc[k][layer - self.model.expert_off].add_(self.slot[k])
        self.pending.clear()


def shard_experts(model, opt, stream=False):
    """Keep only this process's layers of the experts' fp32 weights and momentum (after the first sync)."""
    global expert_shard
    import torch
    l0, l1 = own_layers(model.cfg)
    for k in EXPERT:
        model.master[k] = model.master[k][l0:l1].clone()
        opt.mom[k] = opt.mom[k][l0:l1].clone()
    model.expert_off = opt.expert_off = l0
    model.sharded_keys = EXPERT          # (the sampler and diag read these from the bf16 working copies)
    if stream:
        assert model.moe_backend == "quack" and opt.fused
        for k in EXPERT:
            model.acc[k] = torch.zeros_like(model.master[k])
        model.expert_stream = ExpertStream(model)
    expert_shard = True
    torch.cuda.empty_cache()


def derived_skip():
    """What refresh_derived must leave alone: with expert sharding the experts' working copies (gather wrote them)."""
    return EXPERT if expert_shard else ()


def expert_full(model, opt):
    """For a checkpoint with expert sharding: every layer's experts' fp32 weights and momentum, gathered from the owners
    a layer at a time (all processes take part). Returns ({k: cpu tensor [L, ...]} of the weights, of the momentum) in
    process 0, (None, None) in the others."""
    import torch
    import torch.distributed as dist
    cfg, L = model.cfg, model.cfg.n_layer
    out = ({}, {})
    for k in EXPERT:
        for j, (src_d, dt) in enumerate(((model.master, torch.float32), (opt.mom, torch.bfloat16))):
            shape = model.work[k].shape[1:]
            full = torch.empty((L, *shape), dtype=dt) if not RANK else None
            if full is not None:
                full = full.pin_memory()
            buf = torch.empty(shape, dtype=dt, device=model.work[k].device)
            for l in range(L):
                o = owner(cfg, l)
                if RANK == o:
                    buf.copy_(src_d[k][l - model.expert_off])
                dist.broadcast(buf, src=o)
                if not RANK:
                    full[l].copy_(buf)
            if not RANK:
                out[j][k] = full
    return out if not RANK else (None, None)


def owner(cfg, l):
    return l * WORLD // cfg.n_layer


def own_layers(cfg):
    """(first, end) of this process's layers."""
    mine = [l for l in range(cfg.n_layer) if owner(cfg, l) == RANK]
    return mine[0], mine[-1] + 1


def layer_parts(d, cfg, l, skip=()):
    """The Muon matrices of layer l in a dict laid out like FastModel.master (master, acc or the momentum)."""
    out = [d[k][l] for k in MUON_KINDS if k in d and k not in skip]
    if l in cfg.gqa_layers and "w_qkv" in d:
        out.append(d["w_qkv"][cfg.gqa_layers.index(l)])
    if l in cfg.kda_layers:
        i = cfg.kda_layers.index(l)
        out += [d[k][i] for k in ("kda_w", "kda_f2", "kda_g2") if k in d]
    return out


def reduce_layer(model, l):
    """Start summing layer l's Muon gradients into its owner (asynchronous: NCCL waits for the work queued so far)."""
    import torch.distributed as dist
    dst = owner(model.cfg, l)
    for t in layer_parts(model.acc, model.cfg, l, skip=EXPERT if model.expert_stream else ()):
        _pending.append(dist.reduce(t, dst=dst, async_op=True))
    _sent.add(l)


def finish_step(model, step_bytes):
    """Sharded counterpart of sum_step: the layers not yet sent, then the Adam gradients, counts and loss summed over all.
    Returns the step's bytes summed the same way."""
    import torch
    import torch.distributed as dist
    from .optim import MUON
    cfg = model.cfg
    if model.expert_stream:
        model.expert_stream.drain()
    for l in range(cfg.n_layer):
        if l not in _sent:
            reduce_layer(model, l)
    for k, v in model.acc.items():
        if k not in MUON or k.startswith("mtp_"):      # (the MTP head's matrices belong to no layer: summed in all,
            _pending.append(dist.all_reduce(v, async_op=True))      # every process steps them)
    for w in _pending:
        w.wait()
    _pending.clear(); _sent.clear()
    dist.all_reduce(model.counts)
    dist.all_reduce(model.loss_sum.view(1))
    n = torch.stack([torch.as_tensor(model.n_tokens, dtype=torch.int64, device=step_bytes.device), step_bytes])
    dist.all_reduce(n)
    model.n_tokens = int(n[0])
    return n[1]


def publish(model, name):
    """Start the all-gather once all locally owned rows have been updated."""
    import torch.distributed as dist
    if expert_shard and model.cfg.n_layer % WORLD == 0:
        assert model.cfg.fast20 and name in EXPERT
        lo, hi = own_layers(model.cfg)
        buf = model.work[name]
        if not hasattr(model, "_publishing"):
            model._publishing = {}
        assert name not in model._publishing
        model._publishing[name] = dist.all_gather_into_tensor(buf, buf[lo:hi], async_op=True)


def gather(model, d=None):
    """Every owner sends its layers' Muon matrices of d (default: the fp32 master weights) to all."""
    import torch.distributed as dist
    master = d is None
    d = model.master if d is None else d
    work = []
    grouped = expert_shard and master and model.cfg.fast20 and model.cfg.n_layer % WORLD == 0
    if grouped:
        # Contiguous owners of equal size. The local input is already at the
        # rank's offset in the destination (NCCL in-place all-gather).
        lo, hi = own_layers(model.cfg)
        sent = getattr(model, "_publishing", {})
        for k in EXPERT:
            if k in sent:
                work.append(sent.pop(k))
            else:
                weight = model.work[k]
                work.append(dist.all_gather_into_tensor(weight, weight[lo:hi], async_op=True))
    for l in range(model.cfg.n_layer):
        parts = layer_parts(d, model.cfg, l, skip=EXPERT if expert_shard else ())
        if expert_shard and master and not grouped:                     # (the momentum's sharded experts: expert_full, for checkpoints)
            parts += [model.work[k][l] for k in EXPERT]
        for t in parts:
            work.append(dist.broadcast(t, src=owner(model.cfg, l), async_op=True))
    for w in work:
        w.wait()


def agree(flag):
    """True in every process if it is true in any."""
    import torch
    import torch.distributed as dist
    t = torch.tensor([int(bool(flag))], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t[0])


def _state(model, opt):
    """(name, tensor) of everything an optimizer step changes and every process holds (sharded: not the momentum)."""
    sk = EXPERT if expert_shard else ()                 # (sharded experts: their bf16 working copies are compared)
    return ([(k, v) for k, v in model.master.items() if k not in sk] + [("working copy of " + k, model.work[k]) for k in sk]
            + [("router bias", model.bias)]
            + ([("momentum of " + k, v) for k, v in opt.mom.items()] if not opt.sharded else [])
            + [(f"Adam moment {i + 1} of {k}", t) for k, pair in opt.adam.items() for i, t in enumerate(pair)])


def sync(model, opt, everything=False):
    """Every process takes the weights and the optimizer state of process 0 (everything: the momentum too, also when
    sharded: at the start, where all hold the same)."""
    import torch.distributed as dist
    for _, t in _state(model, opt) + ([("momentum of " + k, v) for k, v in opt.mom.items()
                                       if k not in derived_skip()] if everything and opt.sharded else []):
        dist.broadcast(t, src=0)
    if RANK:
        model.refresh_derived(skip=derived_skip())


def check(model, opt):
    """Do the processes hold the same weights and optimizer state? Compare two checksums of every tensor (the sum of
    its entries and of their absolute values). Where they differ, all take the state of process 0. Returns what
    differed: [(name, difference of the sums as a fraction of the sum of absolute values)]."""
    global resyncs
    import torch
    import torch.distributed as dist
    state = _state(model, opt)
    if model.cfg.fast20:
        from .fast20 import checksum
        sums = torch.stack([checksum(t) for _, t in state])
    else:
        # in pieces of 16M entries: t.abs() of a whole expert tensor is an 8.6 GB temporary, and the memory it leaves
        # fragmented made a 16-row micro-batch run out of memory at the next step (job 3219818, 30 Nov)
        piece = lambda t, f: torch.stack([f(c) for c in t.reshape(-1).split(1 << 24)]).sum()
        sums = torch.stack([piece(t, f) for _, t in state for f in (lambda c: c.sum(dtype=torch.float64),
                                                                    lambda c: c.abs().sum(dtype=torch.float64))]).view(-1, 2)
    hi, lo = sums.clone(), sums.clone()
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    off = (hi != lo).any(1)
    # The fused checksums need only a small array of partials. Keep the
    # reusable activation storage for the next step. The old piecewise
    # checks still need to release their fragmented temporary allocations.
    if not model.cfg.fast20:
        torch.cuda.empty_cache()
    if not bool(off.any()):
        return []
    resyncs += 1
    apart = ((hi - lo).abs().amax(1) / hi[:, 1].clamp_min(1e-30)).tolist()
    sync(model, opt)
    return [(state[k][0], apart[k]) for k in torch.nonzero(off).flatten().tolist()]


def close():
    """Leave the group; process 0 waits for the others to end."""
    import torch.distributed as dist
    dist.destroy_process_group()
    for p in _procs:
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
