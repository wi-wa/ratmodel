#!/usr/bin/env python3
"""GPU probe-training worker for the kimi-grid labeler. Runs on birget; the VPS server (labeler/server.py) starts it
with `arun` when the user presses "wake up" on the page, reaches it through an ssh port forward, and stops it on
"shut down".

  CUDA_VISIBLE_DEVICES=5,6 python -u worker.py --port 23456 --token-file worker/token --emb emb_layers --reserve-gb 20

At start it memory-maps the per-layer embedding files, reserves --reserve-gb per GPU in torch's caching allocator and
runs a warm-up training, so a train request starts at once; a job copies the labeled traces' rows of each layer it
needs to the GPU (cached, TAB_KEEP layers per GPU). Every request must carry the token
(X-Token header): it listens on 127.0.0.1 of a shared machine.

Inputs: hidden states of layer `layer` (1..35: residual stream after block t; 36: after the final norm).
Probe per model: z = standardized cat(x[i-k..i+k]) (final hidden states, zeros outside the trace),
x = W0b gelu_tanh(W2 z + b2) + b0b (W2: (2k+1)d -> h, W0b: h -> h), `layers` times x += Wla gelu_tanh(Wlb x + blb) + bla
(h -> h -> h), p = sigmoid(w . x + b1). Matrices init N(0, 1/sqrt(fan_in)), biases 0. Train/val split by trace.
All models of a job (grid combination x seed) train at the same time as one stacked batch; a model's own lr, weight
decay, dropout, h, k, layers and validation split are per-model tensors. Adam (betas 0.9, 0.98; lr schedule: linear
warmup over the first 10% of steps, constant, linear decay to 0 over the last 50%), (optionally class-balanced) mean
log loss, L2 = wd/2 * sum of squared matrix entries, inverted dropout on the input and on every gelu output.
"""
import argparse, hmac, io, itertools, json, math, os, queue, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--token-file", required=True)
ap.add_argument("--emb", required=True, help="comma-separated dirs, each with L01..L36.npy + index.json")
ap.add_argument("--reserve-gb", type=float, default=20)
ARGS = ap.parse_args()
TOKEN = open(ARGS.token_file).read().strip()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
BETAS, EPS = (0.9, 0.98), 1e-8
GRID_KEYS = ("h", "lr", "wd", "drop_in", "drop_hid", "val_frac", "balance", "ctx", "layers", "layer")
STATE = {"state": "loading", "gpus": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "error": None}
JOB = {"id": 0, "running": False}
PROBE = {"id": None, "npz": None}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def trace_u(idx):
    """Fixed validation draw of trace idx, same as the VPS server's: the trace is validation iff u < val_frac."""
    return np.random.default_rng(1000 + idx).random()


# ---------- embeddings: one or more dirs (--emb a,b: Kimi, Qwen agent turns), per layer one memory-mapped (T, d) fp16
# file each; OFF[idx] = (dir, first row, n tokens) ----------
EDIRS = ARGS.emb.split(",")
OFF = {int(k): (pi, v[0], v[1]) for pi, d in enumerate(EDIRS) for k, v in json.load(open(os.path.join(d, "index.json"))).items()}
LAYERS = sorted(int(f[1:3]) for f in os.listdir(EDIRS[0]) if f.startswith("L") and f.endswith(".npy"))   # now only [12]
NLAYER = LAYERS[-1]
MM = {(pi, l): np.load(os.path.join(d, f"L{l:02d}.npy"), mmap_mode="r") for pi, d in enumerate(EDIRS) for l in LAYERS}
D = MM[(0, NLAYER)].shape[1]
DEVS = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
TAB = {}                                              # (dev, layer, segs) -> GPU table of the job's traces, LRU
TAB_KEEP = 3


def table(dev, layer, segs):
    """Rows of the traces segs [(row0, n), ...] at `layer`, concatenated, on dev (cached; at most TAB_KEEP per dev)."""
    key = (dev, layer, segs)
    if key in TAB:
        TAB[key] = TAB.pop(key); return TAB[key]
    mine = [k for k in TAB if k[0] == dev]
    for k in mine[:max(0, len(mine) - TAB_KEEP + 1)]:
        del TAB[k]
    a = np.concatenate([MM[(pi, layer)][o:o + n] for pi, o, n in segs])
    TAB[key] = torch.as_tensor(a, device=dev)
    return TAB[key]


def dataset(labels, neg):
    """Rows, labels, validation draws and trace row bounds [lo, hi) of every labeled token (1 = pos, 0 = neg), in the
    coordinates of table(dev, layer, segs): the labeled traces' rows concatenated; segs = their (row0, n) in the files."""
    rows, ys, los, his, us, segs, o = [], [], [], [], [], [], 0
    for k in sorted(set(labels) | set(neg), key=int):
        idx = int(k)
        if idx not in OFF:
            continue
        n = OFF[idx][2]
        lab = np.full(n, -1, np.int8)
        lab[[q for q in neg.get(k, []) if q < n]] = 0
        lab[[q for q in labels.get(k, []) if q < n]] = 1
        pos = np.nonzero(lab >= 0)[0]
        if not len(pos):
            continue
        rows.append(o + pos); ys.append(lab[pos].astype(np.float32))
        los.append(np.full(len(pos), o)); his.append(np.full(len(pos), o + n))
        us.append(np.full(len(pos), trace_u(idx), np.float32)); segs.append(OFF[idx]); o += n
    if not rows:
        z = np.zeros(0, np.int64)
        return z, np.zeros(0, np.float32), np.zeros(0, np.float32), z, z, ()
    return np.concatenate(rows), np.concatenate(ys), np.concatenate(us), np.concatenate(los), np.concatenate(his), tuple(segs)


# ---------- training ----------
def split_metrics(logit, y, S, W):
    """Per model (rows): loss (weighted mean log loss over split S), pos, neg, bacc, n_pos, n_neg."""
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, y.expand_as(logit), reduction="none")
    Sf = S.float(); P = Sf * y; N = Sf * (1 - y)
    npos, nneg = P.sum(1), N.sum(1)
    out = dict(loss=(W * bce).sum(1) / Sf.sum(1), pos=(p * P).sum(1) / npos, neg=1 - (p * N).sum(1) / nneg,
               bacc=(((p > .5).float() * P).sum(1) / npos + ((p < .5).float() * N).sum(1) / nneg) / 2)
    out = {k: v.float().cpu().numpy() for k, v in out.items()}
    out["n_pos"], out["n_neg"] = npos.cpu().numpy(), nneg.cpu().numpy()
    return out


def rows_of(m, i):
    """Metrics dict of model i, NaN -> None."""
    return {k: (None if not np.isfinite(v[i]) else (int(v[i]) if k.startswith("n_") else float(v[i]))) for k, v in m.items()}


def class_w(y, S, balance):
    """Weights over split S: 1, or n/(2 n_pos) and n/(2 n_neg) when balanced; 0 outside S."""
    Sf = S.float(); n = Sf.sum(1, keepdim=True)
    npos = (Sf * y).sum(1, keepdim=True).clamp(min=1); nneg = (Sf * (1 - y)).sum(1, keepdim=True).clamp(min=1)
    wb = torch.where(y.bool(), n / (2 * npos), n / (2 * nneg))
    return Sf * torch.where(balance[:, None], wb, torch.ones_like(wb))


def train_chunk(dev, models, data, epochs, batch, log_at, on_log, stop, keep_params, gen_seed, on_epoch=None, on_final=None):
    """Train the models (dicts with GRID_KEYS + seed) of one chunk at the same time on device dev. All models of a
    chunk share val_frac. Input of token i with context k: z = standardized cat(x[i-k], ..., x[i+k]) (zeros outside
    the trace); x = W0b gelu(W2 z + b2) + b0b; `layers` times x += Wla gelu(Wlb x + blb) + bla (all h x h);
    logit = w . x + b1. Models with smaller k / h / layers than the chunk's max have the extra parts masked."""
    rows, y_np, u_np, lo, hi, segs = data
    layer = models[0]["layer"]; assert all(m["layer"] == layer for m in models)
    EMBT = table(dev, layer, segs)
    M = len(models); H = max(m["h"] for m in models); K = max(m["ctx"] for m in models); O = 2 * K + 1
    L = max(m["layers"] for m in models)
    vf = models[0]["val_frac"]; assert all(m["val_frac"] == vf for m in models)   # chunks share val_frac and layer
    t = lambda key, dt=torch.float32: torch.tensor([m[key] for m in models], dtype=dt, device=dev)
    lr, wd, p_in, p_hid = t("lr"), t("wd"), t("drop_in"), t("drop_hid")
    hs, ks, ls = t("h", torch.long), t("ctx", torch.long), t("layers", torch.long); balance = t("balance", torch.bool)
    rows_t = torch.as_tensor(rows, device=dev)
    offs = torch.arange(-K, K + 1, device=dev)
    nb = rows_t[None, :] + offs[:, None]                                             # (O, N) neighbour rows
    valid = (nb >= torch.as_tensor(lo, device=dev)[None]) & (nb < torch.as_tensor(hi, device=dev)[None])
    Xo = EMBT[nb.clamp(0, EMBT.shape[0] - 1)].float() * valid[..., None]      # (O, N, d), 0 outside trace
    y = torch.as_tensor(y_np, device=dev); u = torch.as_tensor(u_np, device=dev)
    N = len(y)
    tr1 = u >= vf
    TR = tr1[None, :].expand(M, N); VA = ~TR
    if int((y[tr1] == 1).sum()) == 0 or int((y[tr1] == 0).sum()) == 0:
        raise ValueError("need positive and negative labels in every training split")
    if int((y[~tr1] == 1).sum()) == 0 or int((y[~tr1] == 0).sum()) == 0:
        raise ValueError(f"validation traces at val fraction {vf} have no positive or no negative labels")
    mu = Xo[K][tr1].mean(0); sd = Xo[K][tr1].std(0, unbiased=False) + 1e-6           # center-token train stats
    Zg = (Xo - mu) / sd                                                              # (O, N, d); folded back at export
    del Xo
    Wtr, Wva = class_w(y, TR, balance), class_w(y, VA, balance)
    hmask = (torch.arange(H, device=dev)[None, :] < hs[:, None]).float()                      # (M, H)
    kmask = (offs.abs()[None, :] <= ks[:, None]).float()                                       # (M, O)
    lmask = torch.arange(L, device=dev)[None, :] < ls[:, None]                                 # (M, L)
    W2 = torch.zeros((M, H, O, D), device=dev); W0b = torch.zeros((M, H, H), device=dev); w = torch.zeros((M, H), device=dev)
    Wlb = torch.zeros((M, L, H, H), device=dev); Wla = torch.zeros((M, L, H, H), device=dev)
    for i, m in enumerate(models):                                   # per-model init from its seed: N(0, 1/sqrt(fan_in))
        g = torch.Generator(device=dev).manual_seed(int(m["seed"]))
        h, k = m["h"], m["ctx"]
        W2[i, :h, K - k:K + k + 1] = torch.randn((h, 2 * k + 1, D), device=dev, generator=g) / math.sqrt((2 * k + 1) * D)
        W0b[i, :h, :h] = torch.randn((h, h), device=dev, generator=g) / math.sqrt(h)
        w[i, :h] = torch.randn(h, device=dev, generator=g) / math.sqrt(h)
        for l in range(m["layers"]):
            Wlb[i, l, :h, :h] = torch.randn((h, h), device=dev, generator=g) / math.sqrt(h)
            Wla[i, l, :h, :h] = torch.randn((h, h), device=dev, generator=g) / math.sqrt(h)
    zb = lambda *s: torch.zeros(s, device=dev)
    P = {"W2": W2, "b2": zb(M, H), "W0b": W0b, "b0b": zb(M, H), "Wlb": Wlb, "blb": zb(M, L, H), "Wla": Wla, "bla": zb(M, L, H),
         "w": w, "b1": zb(M, 1)}
    for v in P.values():
        v.requires_grad_(True)
    mom = {k: torch.zeros_like(v) for k, v in P.items()}; vel = {k: torch.zeros_like(v) for k, v in P.items()}
    gen = torch.Generator(device=dev).manual_seed(gen_seed)
    any_in, any_hid = bool((p_in > 0).any()), bool((p_hid > 0).any())
    hm = hmask[:, None, :]

    def logits(Zs, train):
        """Zs: shared (O, n, d) or per-model (M, b, O, d) standardized inputs -> (M, n) logits."""
        W2e = P["W2"] * kmask[:, None, :, None]
        if train and any_in:
            if Zs.dim() == 3:
                Zs = Zs.permute(1, 0, 2)[None].expand(M, -1, -1, -1)
            Zs = Zs * ((torch.rand(Zs.shape, device=dev, generator=gen) >= p_in[:, None, None, None]) / (1 - p_in)[:, None, None, None])
        if Zs.dim() == 3:
            A = torch.einsum("ond,mhod->mnh", Zs, W2e)
        else:
            A = torch.bmm(Zs.reshape(M, Zs.shape[1], O * D), W2e.reshape(M, H, O * D).transpose(1, 2))

        def act(A):                                       # gelu, padded units zeroed, hidden dropout
            G = F.gelu(A, approximate="tanh") * hm
            if train and any_hid:
                G = G * ((torch.rand(G.shape, device=dev, generator=gen) >= p_hid[:, None, None]) / (1 - p_hid)[:, None, None])
            return G
        X = (torch.bmm(act(A + P["b2"][:, None, :]), P["W0b"].transpose(1, 2)) + P["b0b"][:, None, :]) * hm
        for l in range(L):                                # residual h -> h MLPs; models with fewer layers skip
            G = act(torch.bmm(X, P["Wlb"][:, l].transpose(1, 2)) + P["blb"][:, l, None, :])
            Xn = X + (torch.bmm(G, P["Wla"][:, l].transpose(1, 2)) + P["bla"][:, l, None, :]) * hm
            X = torch.where(lmask[:, l, None, None], Xn, X)
        return (X * P["w"][:, None, :]).sum(-1) + P["b1"]

    def evaluate(ep):
        with torch.no_grad():
            lg = torch.cat([logits(Zg[:, a:a + 4096], False) for a in range(0, N, 4096)], 1)
            on_log(ep, split_metrics(lg, y, TR, Wtr), split_metrics(lg, y, VA, Wva))
            if on_final is not None and ep == epochs:               # final logits of every model, for the ensemble curve
                on_final(lg.float().cpu(), y.cpu(), tr1.cpu(), balance.cpu())

    ntr = int(tr1.sum())
    full = batch <= 0 or batch >= ntr
    tr_idx = torch.nonzero(tr1).squeeze(1)
    T = epochs * (1 if full else math.ceil(ntr / batch))              # total optimizer steps
    WU, CD = max(1, math.ceil(0.1 * T)), max(1, math.ceil(0.5 * T))
    sched = lambda s: min(1.0, s / WU, (T - s + 1) / CD)               # s = 1..T: warmup, constant, linear decay
    step = 0
    for ep in range(epochs + 1):
        if on_epoch:
            on_epoch(ep)
        if ep in log_at:
            evaluate(ep)
        if ep == epochs or stop():
            break
        if full:
            batches = [None]
        else:
            order = tr_idx[torch.rand((M, ntr), device=dev, generator=gen).argsort(1)]   # per-model shuffle of train rows
            batches = [order[:, a:a + batch] for a in range(0, ntr, batch)]
        for ix in batches:
            if ix is None:
                Zb, yb, wb, cnt = Zg, y.expand(M, N), Wtr, TR.float().sum(1)
            else:
                Zb = Zg[:, ix].permute(1, 2, 0, 3); yb = y[ix]; wb = torch.gather(Wtr, 1, ix)
                cnt = torch.full((M,), float(ix.shape[1]), device=dev)
            lg = logits(Zb, True)
            loss = ((wb * F.binary_cross_entropy_with_logits(lg, yb, reduction="none")).sum(1) / cnt).sum()
            l2 = (P["W2"] ** 2).sum((1, 2, 3)) + (P["W0b"] ** 2).sum((1, 2)) + (P["Wlb"] ** 2).sum((1, 2, 3)) \
                + (P["Wla"] ** 2).sum((1, 2, 3)) + (P["w"] ** 2).sum(1)
            loss = loss + (wd / 2 * l2).sum()
            grads = [torch.zeros_like(v) if gk is None else gk
                     for v, gk in zip(P.values(), torch.autograd.grad(loss, list(P.values()), allow_unused=True))]
            step += 1
            with torch.no_grad():
                for (k, v), gk in zip(P.items(), grads):
                    mom[k].mul_(BETAS[0]).add_(gk, alpha=1 - BETAS[0]); vel[k].mul_(BETAS[1]).addcmul_(gk, gk, value=1 - BETAS[1])
                    upd = (mom[k] / (1 - BETAS[0] ** step)) / ((vel[k] / (1 - BETAS[1] ** step)).sqrt() + EPS)
                    v.sub_((sched(step) * lr).view(-1, *([1] * (v.dim() - 1))) * upd)
    if not keep_params:
        return None
    out = []
    with torch.no_grad():
        for i, m in enumerate(models):                     # fold standardization into W2, b2; blocks ordered -k..k
            h, k, nl = m["h"], m["ctx"], m["layers"]
            Wb = P["W2"][i, :h, K - k:K + k + 1]                                       # (h, 2k+1, d)
            out.append({kk: v.cpu().numpy() for kk, v in dict(
                W2=(Wb / sd).reshape(h, (2 * k + 1) * D), b2=P["b2"][i, :h] - torch.einsum("hod,d->h", Wb, mu / sd),
                W0b=P["W0b"][i, :h, :h], b0b=P["b0b"][i, :h], Wlb=P["Wlb"][i, :nl, :h, :h], blb=P["blb"][i, :nl, :h],
                Wla=P["Wla"][i, :nl, :h, :h], bla=P["bla"][i, :nl, :h], w=P["w"][i, :h], b1=P["b1"][i]).items()})
    return out


def chunk_size(n, batch, O, H, drop_in, L=0):
    """Models per chunk so that one chunk's tensors stay within ~70% of the reserve (shared inputs O*n*d excluded)."""
    rows = min(batch, n) if batch > 0 else (n if drop_in else 0)       # per-model input copies (minibatch / input dropout)
    per_model = rows * O * D * 4 * 3 + n * H * 4 * 8 * (2 * L + 2) + H * O * D * 4 * 5 + (2 * L + 1) * H * H * 4 * 5
    budget = ARGS.reserve_gb * 0.7e9 - n * O * D * 4 * 2
    return max(1, int(max(budget, 1e9) // max(per_model, 1)))


def avg(ms):
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms if m[k] is not None]
        out[k] = (v[0] if k.startswith("n_") else float(np.mean(v))) if v else None
    return out


def ensemble_curve(lgs, y, tr, bal):
    """Train/val metrics of the ensemble of the first k models (p = mean of their probabilities, as the tagger uses),
    k = 1..len(lgs); same splits and class weights as the per-model curves; float64 so the loss is exact."""
    P = torch.sigmoid(torch.stack(lgs).double()); S = len(lgs)
    cum = (P.cumsum(0) / torch.arange(1, S + 1, dtype=torch.float64)[:, None]).clamp(1e-12, 1 - 1e-12)
    logit = torch.log(cum) - torch.log1p(-cum); y = y.double()
    TR = tr[None].expand(S, len(y)); VA = ~TR; b = torch.full((S,), bool(bal))
    mtr = split_metrics(logit, y, TR, class_w(y, TR, b).double()); mva = split_metrics(logit, y, VA, class_w(y, VA, b).double())
    return [dict(k=i + 1, train=rows_of(mtr, i), val=rows_of(mva, i)) for i in range(S)]


def run_job(req, job):
    grid, S, E, B = req["grid"], req["num_seeds"], req["epochs"], req["batch"]
    data = dataset(req["labels"], req["neg"])
    y = data[1]
    if len(y) == 0:
        raise ValueError("no labels")
    combos = [dict(zip(GRID_KEYS, vals)) for vals in itertools.product(*(grid[k] for k in GRID_KEYS))]
    is_grid = len(combos) > 1
    models = [dict(c, seed=s, combo=ci) for ci, c in enumerate(combos) for s in range(S)]
    job.update(n_models=len(models), n_combos=len(combos), grid=is_grid, models_done=0, epoch=0)
    log_at = {E} if is_grid else set(np.unique(np.linspace(0, E, min(E, 200) + 1).astype(int)).tolist())
    hist = [[] for _ in models]; finals = [None] * len(models); params = [None] * len(models)
    final_lg = [None] * len(models); fin = {}
    job["hist"] = hist                                                 # live: job_view averages what is there
    q = queue.Queue()                                                # chunks share val_frac; sized by memory
    for ly, vf in sorted({(m["layer"], m["val_frac"]) for m in models}):
        ids = [i for i, m in enumerate(models) if m["val_frac"] == vf and m["layer"] == ly]
        sub = [models[i] for i in ids]
        cs = chunk_size(len(y), B, 2 * max(m["ctx"] for m in sub) + 1, max(m["h"] for m in sub), any(m["drop_in"] > 0 for m in sub),
                        max(m["layers"] for m in sub))
        for a in range(0, len(ids), cs):
            q.put(ids[a:a + cs])
    errors = []

    def worker(dev):
        while not errors and not job.get("stop"):
            try:
                ids = q.get_nowait()
            except queue.Empty:
                return
            def on_log(ep, mtr, mva, ids=ids):
                for j, i in enumerate(ids):
                    pt = dict(epoch=ep, train=rows_of(mtr, j), val=rows_of(mva, j))
                    hist[i].append(pt); finals[i] = pt
            def on_final(lg, yy, trm, bal, ids=ids):
                for j, i in enumerate(ids):
                    final_lg[i] = lg[j]
                fin.update(y=yy, tr=trm, bal=bool(bal[0]))
            try:
                ps = train_chunk(dev, [models[i] for i in ids], data, E, B, log_at, on_log, lambda: job.get("stop"),
                                 not is_grid, gen_seed=job["id"] % 2 ** 31 + ids[0], on_epoch=lambda ep: job.update(epoch=ep),
                                 on_final=None if is_grid else on_final)
                if ps:
                    for i, p in zip(ids, ps):
                        params[i] = p
                job["models_done"] += len(ids)
            except Exception as ex:
                errors.append(ex)

    ths = [threading.Thread(target=worker, args=(d,)) for d in DEVS]
    for th in ths: th.start()
    for th in ths: th.join()
    if errors:
        raise errors[0]
    if job.get("stop"):
        return
    if is_grid:
        job["results"] = [dict(cfg=c, train=avg([finals[i]["train"] for i in range(len(models)) if models[i]["combo"] == ci]),
                               val=avg([finals[i]["val"] for i in range(len(models)) if models[i]["combo"] == ci]))
                          for ci, c in enumerate(combos)]
        return
    if S > 1 and all(x is not None for x in final_lg):
        job["ensemble"] = ensemble_curve(final_lg, fin["y"], fin["tr"], fin["bal"])
    score = [(finals[i]["val"]["bacc"] if finals[i]["val"]["bacc"] is not None else -1) for i in range(len(models))]
    best = int(np.argmax(score)); p = params[best]
    meta = dict(cfg=dict(combos[0], epochs=E, batch=B, num_seeds=S), seed=best, final=finals[best],
                seed_mean=dict(train=avg([f["train"] for f in finals]), val=avg([f["val"] for f in finals])))
    buf = io.BytesIO()
    np.savez(buf, **{k: v[None] if k not in ("mu", "sd") else v for k, v in p.items()}, meta=json.dumps(meta))
    PROBE.update(id=job["id"], npz=buf.getvalue())
    job["best_seed"] = best


def history_view(h):
    """Per logged epoch, metrics averaged over the models (seeds) that reached it (single-combination jobs)."""
    out = []
    for i in range(max((len(r) for r in h), default=0)):
        pts = [r[i] for r in h if len(r) > i]
        out.append(dict(epoch=pts[0]["epoch"], seeds=len(pts), train=avg([q["train"] for q in pts]), val=avg([q["val"] for q in pts])))
    return out


JOB_LOCK = threading.Lock()


def start_job(req):
    with JOB_LOCK:
        if JOB.get("running"):
            raise ValueError("training already running")
        if STATE["state"] != "ready":
            raise ValueError("worker not ready")
        JOB.clear(); JOB.update(id=int(req["id"]), running=True, error=None, done=False, cfg=req["cfg"])
    job = JOB

    def work():
        t0 = time.time()
        try:
            run_job(req, job)
            job["done"] = not job.get("stop")
        except Exception as ex:
            job["error"] = str(ex); log("job error:", traceback.format_exc())
        finally:
            job["seconds"] = round(time.time() - t0, 2); job["running"] = False
            log("job", job["id"], "finished in", job["seconds"], "s, error:", job["error"])
    threading.Thread(target=work, daemon=True).start()


def job_view():
    j = {k: v for k, v in JOB.items() if k not in ("hist", "results")}
    if JOB.get("grid"):
        j["results"] = JOB.get("results")
    else:
        j["history"] = history_view(list(JOB.get("hist") or []))
    return j


# ---------- http ----------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def ok(self):
        return hmac.compare_digest(self.headers.get("X-Token", ""), TOKEN)

    def do_GET(self):
        if not self.ok():
            return self.reply(403, {"error": "forbidden"})
        if self.path == "/status":
            return self.reply(200, STATE)
        if self.path == "/job":
            return self.reply(200, job_view())
        if self.path.startswith("/probe"):
            if PROBE["npz"] is None:
                return self.reply(404, {"error": "no probe"})
            return self.reply(200, PROBE["npz"], "application/octet-stream")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.ok():
            return self.reply(403, {"error": "forbidden"})
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/train":
                start_job(body); return self.reply(200, {"ok": True})
            if self.path == "/stop":
                JOB["stop"] = True; return self.reply(200, {"ok": True})
            if self.path == "/shutdown":
                self.reply(200, {"ok": True}); threading.Thread(target=lambda: (time.sleep(.3), os._exit(0))).start(); return
        except ValueError as ex:
            return self.reply(400, {"error": str(ex)})
        self.reply(404, {"error": "not found"})


def boot():
    try:
        for dev in DEVS:
            free = torch.cuda.mem_get_info(dev)[0]
            want = int(ARGS.reserve_gb * 1e9) - torch.cuda.memory_reserved(dev)
            if want > 0:                                               # reserve: allocate, free -> stays in torch's cache
                blk = torch.empty(min(want, int(free * 0.95)), dtype=torch.uint8, device=dev); del blk
        # warm-up: both code paths (full batch, minibatch + dropout) on every GPU
        ks = list(OFF)[:4]
        lab = {str(k): list(range(0, OFF[k][2], 3)) for k in ks}; neg = {str(k): list(range(1, OFF[k][2], 3)) for k in ks}
        data = dataset(lab, neg)
        for dev in DEVS:
            m = [dict(h=4, lr=1e-2, wd=1e-4, drop_in=0.0, drop_hid=0.0, val_frac=0.5, balance=True, ctx=c, layers=c, layer=NLAYER, seed=s)
                 for s in range(2) for c in (0, 1)]
            train_chunk(dev, m, data, 3, 0, {3}, lambda *a: None, lambda: False, True, 0)
            m = [dict(m[0], drop_in=0.1, drop_hid=0.1)]
            train_chunk(dev, m, data, 2, 64, {2}, lambda *a: None, lambda: False, False, 0)
            torch.cuda.synchronize(dev)
        STATE["reserved_gb"] = [round(torch.cuda.memory_reserved(d) / 1e9, 1) for d in DEVS]
        STATE["state"] = "ready"
        log("ready on", STATE["gpus"], "reserved GB", STATE["reserved_gb"], "traces", len(OFF), "layers", NLAYER)
        for mm in MM.values():                                          # pull the layer files into the page cache
            open(mm.filename, "rb").read()
    except Exception as ex:
        STATE.update(state="error", error=str(ex)); log("boot error:", traceback.format_exc())


if __name__ == "__main__":
    log("starting on GPUs", STATE["gpus"], "port", ARGS.port, "devices", len(DEVS))
    threading.Thread(target=boot, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()
