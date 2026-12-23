"""Batched sampler for RL rollouts: pretrain_and_sft's src/fast_decode.py (FastDecoder) extended.

  - prefix sharing: every prompt is prefilled once, then its state is copied to its n trajectories (fork);
  - the log-probability of every sampled token is returned (the old policy of an RL step);
  - a decode step written for one token per row with fixed shapes, so that it is recorded once as a CUDA graph and
    replayed (no Python or launch overhead per step): stacked depth mixes, the KDA recurrence with one read and one
    write of the state (a CUDA kernel, rl/kda_step.cu; PyTorch fallback), the routed experts as one padded product of
    `cap` tokens per expert plus a short list of single pairs for what does not fit (more than that: Overflow, and
    generate() starts again with twice the room);
  - finished rows stay in the batch (fed a dummy token) until fewer than `shrink` of the rows are live, then the batch
    is compacted: a compaction copies all the keys and values.

The maths is FastDecoder's (bf16 weights and activations; fp32 norms, mixes, router, KDA state, attention logits);
scripts/check_sampler.py compares the two.
"""
import math
import torch
import torch.nn.functional as F

from src.ref_model import rms_norm, route, kda_output, token_embedding, PRE, QUERY
from src.fast_decode import FastDecoder

BIG = ("wte", "lm_head", "w_qkv", "w_o", "kda_w", "kda_f2", "kda_g2", "w_gu", "w_d", "w_vg", "w_qg")


def load_weights(path, device="cuda", base=None, keep=()):
    """A checkpoint of scripts/train.py (or a slim file of save_slim) -> master (matrices bf16, the rest fp32), bias, cfg.
    base (a dict) receives the fp32 originals of the matrices named in keep (for adapters: rl/lora.py)."""
    import json
    from src.config import Config
    st = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    pre = json.loads(st["config"]); pre["adam_betas"] = tuple(pre["adam_betas"])
    cfg = Config(**pre)
    master = {k: (v.to(device).to(torch.bfloat16) if k in BIG else v.to(device).float()) for k, v in st["master"].items()}
    for k in keep:
        base[k] = st["master"][k].to(device).float()
    return master, st["bias"].to(device).float(), cfg, st["config"]


def save_slim(path, master, bias, config):
    torch.save({"master": {k: v.cpu() for k, v in master.items()}, "bias": bias.cpu(), "config": config}, path)


class Overflow(RuntimeError):
    pass


class Sampler(FastDecoder):
    def __init__(self, master, bias, cfg, kda_kernel=True, graph=True, cap_mult=3.0, bucket=384, n_hot=16, small=32):
        super().__init__(master, bias, cfg, 0, 1, act=torch.bfloat16)
        self.kern = None
        if kda_kernel:
            from . import kda_kernel as kk
            self.kern = kk
        self.use_graph, self.cap_mult, self.bucket, self.n_hot = graph, cap_mult, bucket, n_hot
        self.wd_t = self.w["w_d"].transpose(2, 3).contiguous()       # [L, E, h, d]
        self.timing, self.small = None, small
        self.graph, self.Lb = None, 0
        self.over = torch.zeros((), dtype=torch.long, device=self.dev)    # most pairs beyond cap in a layer (since start)
        self.cmax = torch.zeros((), dtype=torch.long, device=self.dev)    # most pairs of an expert outside the n_hot busiest of its layer

    # ------------------------------------------------------------------ state
    def start(self, prompts, n, max_new):
        """Prefill the prompts (lists of ids), copy each state to n rows. Returns the logits after the prompts [len * n, V]."""
        cfg, dev = self.cfg, self.dev
        B0, T = len(prompts), max(map(len, prompts))
        self.B, self.max_len = B0, T
        self.cos, self.sin = self._rope(T + max_new + 1)
        G, Kd = len(self.gvi), len(self.kvi)
        Hk, D, Hd, Dk = cfg.n_kv_head, cfg.head_dim, cfg.n_kda_head, cfg.kda_head_dim
        self.K = torch.zeros(G, B0, Hk, T, D, device=dev, dtype=self.act)
        self.V = torch.zeros(G, B0, Hk, T, D, device=dev, dtype=self.act)
        self.S = torch.zeros(Kd, B0, Hd, Dk, Dk, device=dev)
        self.hist = torch.zeros(Kd, B0, cfg.kda_conv - 1, 3 * cfg.d_model, device=dev)
        self.pos = torch.zeros(B0, dtype=torch.long, device=dev)
        self.hmax = 0
        logits = self.prefill(prompts)
        B = B0 * n
        L = T + max_new + 1
        rep = lambda x: x.repeat_interleave(n, 1)
        K = torch.zeros(G, B, Hk, L, D, device=dev, dtype=self.act)
        V = torch.zeros(G, B, Hk, L, D, device=dev, dtype=self.act)
        K[:, :, :, :T], V[:, :, :, :T] = rep(self.K), rep(self.V)
        self.K, self.V = K, V
        self.S, self.hist = rep(self.S).contiguous(), rep(self.hist).contiguous()
        self.pos = self.pos.repeat_interleave(n)
        self.B, self.max_len = B, L
        self._shape()
        self.over.zero_(); self.cmax.zero_()
        return logits.repeat_interleave(n, 0)

    def _shape(self):
        """What depends on the number of rows: the expert capacity, and the recorded step is dropped."""
        cfg = self.cfg
        pairs = self.B * (cfg.top_k - self.ao)
        self.cap = max(8, math.ceil(self.cap_mult * pairs / (cfg.n_expert - self.ao)))
        self.ovf = max(32, pairs // 64)
        self.hot = self.n_hot
        self.tokP = torch.arange(pairs, device=self.dev) // (cfg.top_k - self.ao)
        self.graph, self.Lb = None, 0

    def _rope(self, T):
        from src.ref_model import rope_tables
        return rope_tables(self.cfg, T, self.dev)

    def compact(self, keep):
        L = self.hmax + 1
        K = torch.zeros(self.K.shape[0], len(keep), *self.K.shape[2:], device=self.dev, dtype=self.act)
        K[:, :, :, :L] = self.K[:, keep, :, :L]
        self.K = K
        V = torch.zeros_like(K)
        V[:, :, :, :L] = self.V[:, keep, :, :L]
        self.V = V
        self.S, self.hist = self.S[:, keep].contiguous(), self.hist[:, keep].contiguous()
        self.pos = self.pos[keep]
        self.B = len(keep)
        self._shape()

    # ------------------------------------------------------------------ one token per row
    def _moe1(self, l, u):
        cfg, w = self.cfg, self.w
        N, d, E, k, ao = u.shape[0], cfg.d_model, cfg.n_expert, cfg.top_k, self.ao
        idx, gates, _ = route(u, self.m["router"][l], self.bias[l], k, cfg.gate_norm)
        out = torch.zeros(N, d, device=u.device, dtype=torch.float32)
        for a in range(ao):
            hid = u @ w["w_gu"][l][a]
            act = F.silu(hid[:, 0::2]) * hid[:, 1::2]
            act = (act.float() * gates[:, a:a + 1]).to(self.act)
            out += (act @ self.wd_t[l][a]).float()
        kk, cap, O = k - ao, self.cap, self.ovf
        Wgu, Wd = w["w_gu"][l], self.wd_t[l]
        ri, rg = idx[:, ao:].reshape(-1), gates[:, ao:].reshape(-1)
        if N <= self.small:                                        # few rows: every (token, expert) pair on its own
            h = torch.bmm(u[self.tokP][:, None, :], Wgu[ri])[:, 0]
            a1 = F.silu(h[:, 0::2]) * h[:, 1::2]
            a1 = (a1.float() * rg[:, None]).to(self.act)
            out.index_add_(0, self.tokP, torch.bmm(a1[:, None, :], Wd[ri])[:, 0].float())
            return out.to(self.act)
        memb = torch.zeros(E, N, dtype=torch.int32, device=u.device)
        memb.view(-1).index_fill_(0, ri * N + self.tokP, 1)        # expert x token: picked
        run = torch.cumsum(memb, 1)
        slot = run[ri, self.tokP].long() - 1                       # a pair's place among its expert's
        counts = run[:, -1].long()
        es, tok, gs = ri, self.tokP, rg
        us = u[tok]
        # the M busiest experts of the layer: a product over all the tokens each (gate 0 where a token did not pick it)
        M = self.hot
        hot = torch.topk(counts, M).indices
        ishot = torch.zeros(E, dtype=torch.bool, device=u.device).index_fill_(0, hot, True)
        Gh = ((ri.view(1, N, kk) == hot[:, None, None]) * rg.view(1, N, kk)).sum(-1)       # [M, N]
        Hh = torch.bmm(u[None].expand(M, N, d), Wgu[hot])
        Ah = F.silu(Hh[..., 0::2]) * Hh[..., 1::2]
        Ah = (Ah.float() * Gh[..., None]).to(self.act)
        out += torch.bmm(Ah, Wd[hot]).float().sum(0)
        cold = ~ishot[ri]
        inm = (slot < cap) & cold
        fi = torch.where(inm, es * cap + slot, E * cap)            # (the last row takes the pairs that do not fit)
        X = torch.zeros(E * cap + 1, d, device=u.device, dtype=self.act)
        X[fi] = us
        Gm = torch.zeros(E * cap + 1, device=u.device)
        Gm[fi] = gs
        H = torch.bmm(X[:-1].view(E, cap, d), Wgu)
        A = F.silu(H[..., 0::2]) * H[..., 1::2]
        A = (A.float() * Gm[:-1].view(E, cap, 1)).to(self.act)
        Y = torch.bmm(A, Wd).view(E * cap, d)
        out.index_add_(0, tok, Y[fi.clamp(max=E * cap - 1)].float() * inm[:, None])
        # the pairs beyond cap: the first O of them one by one, each with its expert's matrices
        ov = (slot >= cap) & cold
        rank = torch.cumsum(ov.long(), 0) - 1
        at = torch.where(ov & (rank < O), rank, O)
        pe = torch.zeros(O + 1, dtype=torch.long, device=u.device).scatter_(0, at, es)[:O]
        pt = torch.zeros(O + 1, dtype=torch.long, device=u.device).scatter_(0, at, tok)[:O]
        pg = torch.zeros(O + 1, device=u.device).scatter_(0, at, gs)
        vld = torch.zeros(O + 1, device=u.device).scatter_(0, at, torch.ones_like(gs))[:O]
        h = torch.bmm(u[pt][:, None, :], Wgu[pe])[:, 0]
        a2 = F.silu(h[:, 0::2]) * h[:, 1::2]
        a2 = (a2.float() * (pg[:O] * vld)[:, None]).to(self.act)
        out.index_add_(0, pt, torch.bmm(a2[:, None, :], Wd[pe])[:, 0].float())
        self.over.copy_(torch.maximum(self.over, ov.sum()))
        self.cmax.copy_(torch.maximum(self.cmax, (counts * ~ishot).max()))
        return out.to(self.act)

    def _attn1(self, l, v, u):
        cfg, w, m = self.cfg, self.w, self.m
        B, d, H, Hk, D, eps = self.B, cfg.d_model, cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.norm_eps
        i, c = self.gi[l], self.gvi[v]
        Lc = self.Lb
        q, k, vv = (u @ w["w_qkv"][i].t()).split((d, cfg.kv_dim, cfg.kv_dim), -1)
        q, k, vv = q.view(B, H, D), k.view(B, Hk, D), vv.view(B, Hk, D)
        cos, sin = self.cos[self.pos][:, None, :], self.sin[self.pos][:, None, :]
        rot = lambda x: torch.cat([x[..., :D // 2].float() * cos - x[..., D // 2:].float() * sin,
                                   x[..., :D // 2].float() * sin + x[..., D // 2:].float() * cos], -1)
        q = rms_norm(rot(q), m["qk_scale"][i][:, None], eps).to(self.act)
        k = rms_norm(rot(k), None, eps).to(self.act)
        if cfg.attn_gate:
            vv = (vv.float() * torch.sigmoid((u @ w["w_vg"][i].t()).float())[..., None]).to(self.act)
        self.K[c][self.rows, :, self.pos] = k
        self.V[c][self.rows, :, self.pos] = vv
        Kc, Vc = self.K[c, :, :, :Lc], self.V[c, :, :, :Lc]          # [B, Hk, Lc, D]
        ratio = cfg.kv_ratio
        qh = q.view(B * Hk, ratio, D)
        att = self._bmm(qh, Kc.reshape(B * Hk, Lc, D).transpose(1, 2)) / math.sqrt(D)     # [B*Hk, ratio, Lc] fp32
        att = att.view(B, Hk * ratio, Lc).masked_fill(self.amask[:, None, :], -float("inf"))
        att = torch.softmax(att, -1).to(self.act)
        o = self._bmm(att.view(B * Hk, ratio, Lc), Vc.reshape(B * Hk, Lc, D)).view(B, H, D)
        if cfg.attn_qgate:
            o = o * torch.sigmoid((u @ w["w_qg"][i].t()).float())[..., None]
        return o.to(self.act).reshape(B, d) @ w["w_o"][l].t()

    def _kda1(self, l, v, u):
        cfg, w, m = self.cfg, self.w, self.m
        B, d, Dk, Hd = self.B, cfg.d_model, cfg.kda_head_dim, cfg.n_kda_head
        i, c = self.ki[l], self.kvi[v]
        pq, pk, pv, f1, g1, wb = (u @ w["kda_w"][i].t()).split((d, d, d, Dk, Dk, Hd), -1)
        new = torch.cat([pq, pk, pv], -1).float()
        hist = self.hist[c]
        taps = m["kda_conv"][i].float()                              # [3d, n], the last tap is the token's own
        y = torch.einsum("bjc,cj->bc", hist, taps[:, :-1]) + new * taps[:, -1]
        hist[:, :-1] = hist[:, 1:].clone()
        hist[:, -1] = new
        q, k, vv = (t.reshape(B, Hd, Dk) for t in F.silu(y).split(d, -1))
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + cfg.norm_eps)).to(self.act).float()
        k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + cfg.norm_eps)).to(self.act).float()
        vv = vv.to(self.act).float()
        f = (f1 @ w["kda_f2"][i].t()).float().view(B, Hd, Dk)
        eg = torch.exp(cfg.kda_floor * torch.sigmoid(m["kda_alog"][i].float().exp()[:, None] * (f + m["kda_dt"][i].float().view(Hd, Dk))))
        beta = torch.sigmoid(wb.float())                             # [B, Hd]
        S = self.S[c]
        if self.kern is not None:
            o = self.kern.kda_step(S, q, k, vv, eg, beta)
        else:
            KQ = torch.stack([k * eg, q * eg], 2)                    # [B, Hd, 2, D]
            R = KQ @ S                                               # (decayed S)^T k and (decayed S)^T q
            r = vv - R[:, :, 0]
            o = R[:, :, 1] + (beta * (k * q).sum(-1))[..., None] * r
            S.mul_(eg[..., None])
            S.view(B * Hd, Dk, Dk).baddbmm_((beta[..., None] * k).reshape(B * Hd, Dk, 1), r.reshape(B * Hd, 1, Dk))
        y = kda_output(cfg, o, g1 @ w["kda_g2"][i].t(), m["kda_gb"][i], m["kda_on"][i]).to(self.act)
        return y @ w["w_o"][l].t()

    @torch.no_grad()
    def step(self, tokens):
        """tokens [B] -> logits [B, V] fp32 (valid until the next step)."""
        if self.graph is None or self.hmax + 1 > self.Lb:
            self.graph = None
            self.Lb = min(self.max_len, self.hmax + self.bucket)   # attention reads this many positions (masked)
            logits = self._step(tokens)                            # this step as it is,
            self.hmax += 1
            if self.use_graph and self.timing is None:             # the following ones recorded once and replayed
                self.tok_in = tokens.clone()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.out = self._step(self.tok_in)
                self.graph = g
            return logits
        self.tok_in.copy_(tokens)
        self.graph.replay()
        self.hmax += 1
        return self.out

    def _step(self, tokens):
        cfg, m, w = self.cfg, self.m, self.w
        B, d, eps = self.B, cfg.d_model, cfg.norm_eps
        dev = self.dev
        self.rows = torch.arange(B, device=dev)
        self.amask = torch.arange(self.Lb, device=dev)[None, :] > self.pos[:, None]
        nsrc = 2 * cfg.n_virtual // cfg.block_sublayers + 2
        Nrm = torch.empty(nsrc, B, d, device=dev)                    # unit-rms copies of the sources (fp32)
        Raw = Nrm if cfg.attnres_norm else torch.empty(nsrc, B, d, device=dev)
        x0 = token_embedding(w["wte"], tokens, cfg)
        Nrm[0] = rms_norm(x0, None, eps)
        if not cfg.attnres_norm:
            Raw[0] = x0.float()
        s, partial = 1, None
        tm = self.timing

        def mix(query, n):
            alpha = torch.softmax(Nrm[:n] @ query.float(), 0)        # [n, B]
            return torch.einsum("sb,sbd->bd", alpha, Raw[:n])

        for sub in range(2 * cfg.n_virtual):
            v, is_moe = sub // 2, sub % 2 == 1
            l = self.sched[v]
            g = m["gains"][v, 2:] if is_moe else m["gains"][v, :2]
            n = s
            if partial is not None:
                Nrm[s] = rms_norm(partial, None, eps)
                if not cfg.attnres_norm:
                    Raw[s] = partial.float()
                n = s + 1
            u = rms_norm(mix(g[QUERY], n), g[PRE], eps).to(self.act)
            if tm is not None:
                torch.cuda.synchronize(); t0 = _now()
            if is_moe:
                out = self._moe1(l, u); kind = "moe"
            elif cfg.is_kda(l):
                out = self._kda1(l, v, u); kind = "kda"
            else:
                out = self._attn1(l, v, u); kind = "attn"
            if tm is not None:
                torch.cuda.synchronize(); tm[kind] = tm.get(kind, 0.0) + _now() - t0
            partial = out if partial is None else partial + out
            if (sub + 1) % cfg.block_sublayers == 0:
                Nrm[s] = rms_norm(partial, None, eps)
                if not cfg.attnres_norm:
                    Raw[s] = partial.float()
                s, partial = s + 1, None
        fin = m["final"]
        x = rms_norm(mix(fin[QUERY], s), fin[PRE], eps).to(self.act)
        logits = (x @ w["lm_head"].t()).float()
        self.pos += 1
        return logits

    # ------------------------------------------------------------------ rollouts
    def generate(self, *a, **kw):
        while True:
            try:
                return self._generate(*a, **kw)
            except Overflow:
                self.cap_mult *= 2
                print(f"    an expert got more pairs than the room for them: again with cap_mult {self.cap_mult}", flush=True)

    @torch.no_grad()
    def _generate(self, prompts, n, max_new, stop, temp=1.0, seed=0, shrink=0.7, progress=None):
        """n sampled trajectories per prompt, each up to max_new tokens or to a token of `stop` (kept as its last token).
        Returns tokens and log-probabilities (lists per trajectory, trajectory j of prompt i at i * n + j) and stats."""
        import time
        dev = self.dev
        gen = torch.Generator(device=dev).manual_seed(seed)
        t0 = time.perf_counter()
        logits = self.start(prompts, n, max_new)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        N = len(prompts) * n
        toks = torch.zeros(N, max_new, dtype=torch.int32, device=dev)
        lps = torch.zeros(N, max_new, device=dev)
        lens = torch.zeros(N, dtype=torch.long, device=dev)
        ids = torch.arange(N, device=dev)                            # trajectory of each row of the batch
        live = torch.ones(N, dtype=torch.bool, device=dev)           # per row of the batch
        stop_t = torch.tensor(sorted(stop), device=dev)
        steps, row_steps, n_compact = 0, 0, 0
        for i in range(max_new):
            lp = torch.log_softmax(logits / temp, -1)
            nxt = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
            li = ids[live]
            toks[li, i] = nxt[live].int()
            lps[li, i] = lp.gather(1, nxt[:, None])[:, 0][live]
            lens[li] = i + 1
            live = live & ~torch.isin(nxt, stop_t)
            nl = int(live.sum())
            steps += 1
            if nl == 0 or i == max_new - 1:
                break
            if nl < shrink * self.B:
                keep = live.nonzero()[:, 0]
                self.compact(keep)
                ids, nxt, live = ids[keep], nxt[keep], live[keep]
                n_compact += 1
            row_steps += self.B
            logits = self.step(nxt)
            if i % 16 == 0 and int(self.over) > self.ovf:
                raise Overflow()
            if progress and (i + 1) % progress == 0:
                torch.cuda.synchronize()
                print(f"    {i + 1} tokens, {nl} of {N} going, batch {self.B}, {time.perf_counter() - t1:.0f} s", flush=True)
        if int(self.over) > self.ovf:
            raise Overflow()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        lens_c = lens.tolist()
        tk, lq = toks.cpu(), lps.cpu()
        stats = dict(rows=N, prefill_s=t1 - t0, decode_s=t2 - t1, steps=steps, row_steps=row_steps, compactions=n_compact,
                     max_pairs=int(self.cmax), cap=self.cap, beyond_cap=int(self.over), tokens=int(lens.sum()), ended=int(N - live.sum()), mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        return [tk[j, :lens_c[j]].tolist() for j in range(N)], [lq[j, :lens_c[j]].tolist() for j in range(N)], stats


def _now():
    import time
    return time.perf_counter()
