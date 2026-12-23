"""The training pass of RL: pretrain_and_sft's FastModel (hand-written forward/backward, src/fast_model.py) with

  - a weight per target token in place of the 0/1 loss mask: the gradient of sum_t weight_t * (-log p(target_t)) * scale
    (REINFORCE: weight = the rollout's advantage on its generated tokens, 0 elsewhere);
  - gradients kept only for the matrices that carry adapters (kda_w, w_qkv, w_o; rl/lora.py projects them onto the
    rank-1 factors) and the small parameters; nothing is computed or stored for the experts, the router, the embedding
    and the unembedding (the expert weight gradients are the dearest part of the full backward);
  - no fp32 masters of the big matrices: `master` is rl.sampler.load_weights's (big matrices bf16), shared with the
    sampler, so a merged adapter (written into master's bf16 matrices in place) is what both run on.
"""
import time
from collections import defaultdict
import torch

from src import kernels as K
from src import cuda_ext as C
from src.fast_model import FastModel, MATRIX, MTP
from src.ref_model import PIN_BIAS

TRAIN = ("kda_w", "w_qkv", "w_o")                 # the stacked matrices that hold the adapted ones
NO_GRAD = ("wte", "lm_head", "w_gu", "w_d", "router", "kda_f2", "kda_g2", "w_vg", "w_qg") + MTP


class _Sink:
    """Stands in for a gradient accumulator that is not wanted."""
    def __getitem__(self, i): return self
    def __setitem__(self, i, v): pass
    def __iadd__(self, o): return self
    def add_(self, *a, **k): return self
    def index_add_(self, *a, **k): return self
    def zero_(self): return self
    def view(self, *a): return self


class RLModel(FastModel):
    def __init__(self, master, bias, cfg):
        dev = master["wte"].device
        act = torch.bfloat16
        self.cfg, self.dev, self.act = cfg, dev, act
        hopper = torch.cuda.get_device_capability()[0] >= 9
        self.moe_backend, self.attn_backend, self.kda_backend = ("quack" if hopper else "torch"), ("fa4" if hopper else "sdpa"), "cuda"
        self.track_gate_stats = False
        L = cfg.n_layer
        self.gi = {l: i for i, l in enumerate(cfg.gqa_layers)}
        self.ki = {l: i for i, l in enumerate(cfg.kda_layers)}
        Lg, Lk = len(self.gi), len(self.ki)
        self.sched = cfg.schedule
        self.first_v = {l: self.sched.index(l) for l in range(L)}
        self.layer_done, self.docs = None, None
        gp = [v for v, l in enumerate(self.sched) if not cfg.is_kda(l)]
        self.gvi = {v: i for i, v in enumerate(gp)}
        self.master = master
        self.acc = {k: (_Sink() if k in NO_GRAD else torch.zeros(v.shape, device=dev)) for k, v in master.items()}
        self.work = {k: (master[k] if master[k].dtype == act else master[k].to(act)) for k in ("wte", "lm_head") + MATRIX if k in master}
        self.vg_mean, self.vg_std = torch.zeros(Lg, cfg.n_kv_head, device=dev), torch.zeros(Lg, cfg.n_kv_head, device=dev)
        self.qg_mean, self.qg_std = torch.zeros(Lg, cfg.n_head, device=dev), torch.zeros(Lg, cfg.n_head, device=dev)
        self.kda_track = torch.zeros(Lk, 3, cfg.n_kda_head, device=dev)
        self.bias = bias
        self.counts = torch.zeros(L, cfg.n_expert, dtype=torch.int64, device=dev)
        self.loss_sum = torch.zeros((), device=dev)
        self.n_tokens = 0
        self.mtp_loss_sum, self.mtp_tokens = torch.zeros((), device=dev), 0
        self.rp = 16
        self.profile, self.prof, self._t = False, defaultdict(float), 0.0
        self.kern = "cuda"
        self.split_on, self._dw_tmp = 16, {}
        self._build_slots()
        self._N = None
        self.refresh_derived()

    replay = None                                                  # (experts [n, expert passes, top_k] of the rows ok [B * T]) to use instead of the router's choice
    route_v = 0                                                    # the expert pass being computed
    route_stat = None                                              # [tokens x passes whose own choice differed, experts that differed, tokens x passes]

    def _route(self, l, u):
        """FastModel's; with self.replay the rows it covers use the experts the sampler used for the token (gates from this
        model's scores of those experts), so that the trainer scores the computation that sampled it."""
        if self.replay is None:
            return super()._route(l, u)
        cfg = self.cfg
        k, E = cfg.top_k, cfg.n_expert
        if self.kern == "cuda" and self.moe_backend == "quack":
            logits = torch.mm(u, self.router3[l], out_dtype=torch.float32)
        else:
            logits = u.float() @ self.master["router"][l].t()
        idx, s_sel, ssum = (C.route if self.kern == "cuda" else K.route)(logits, self.bias[l], k)
        rec, ok = self.replay
        theirs = rec[:, self.route_v].long()
        if self.route_stat is not None:
            miss = k - (idx[ok].long()[:, :, None] == theirs[:, None, :]).any(2).sum(1)
            self.route_stat[0] += int((miss > 0).sum()); self.route_stat[1] += int(miss.sum()); self.route_stat[2] += int(miss.numel())
        x = logits[ok]
        if x.shape[1] == 3 * E:
            x = (x[:, :E] + x[:, E:2 * E]) + x[:, 2 * E:]
        s = torch.sigmoid(x).gather(1, theirs)
        idx[ok], s_sel[ok], ssum[ok] = theirs.int(), s, s.sum(1, keepdim=True)
        gates = s_sel / ssum if cfg.gate_norm else s_sel
        flat = idx.reshape(-1)
        _, perm = torch.sort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E)
        self.counts[l] += counts
        cu = torch.zeros(E + 1, dtype=torch.int32, device=self.dev)
        cu[1:] = counts.cumsum(0)
        tok = torch.div(perm, k, rounding_mode="floor").int()
        rows = torch.empty_like(self.arange_r)
        rows[perm] = self.arange_r
        return dict(idx=idx.long(), s_sel=s_sel, ssum=ssum, gates=gates, cu=cu, tok=tok, rows=rows.view(-1, k), gate_rows=gates.reshape(-1)[perm])

    def refresh_derived(self, skip=()):
        super().refresh_derived(skip=tuple(k for k in self.work if k != "router"))

    def zero_grad(self, skip=()):
        for k, v in self.acc.items():
            v.zero_()

    def free(self):
        """Drop the activations (the sampler needs the memory)."""
        for k in ("trunk", "sv_alpha", "sv_rs", "sv_lg", "sv_rh", "rq", "rk", "sq", "sg"):
            setattr(self, k, None)
        self._N = None
        torch.cuda.empty_cache()

    def _acc_mm(self, acc, a, b, alpha=1.0):
        if not isinstance(acc, _Sink):
            acc.add_((a @ b).float(), alpha=alpha)

    def _moe_bwd(self, l, u, g, c):
        """FastModel's, without the gradients of the expert and router weights."""
        cfg = self.cfg
        w_gu, w_d = self.work["w_gu"][l], self.work["w_d"][l]
        R, h, N = c["tok"].shape[0], cfg.d_expert, u.shape[0]
        H = c["H"]
        quack = self.moe_backend == "quack"
        if quack:
            from quack.gemm_interface import gemm
            from src.fast_model import QUACK_TUNED
        dH = torch.empty(R, 2 * h, dtype=self.act, device=self.dev)
        Ag = torch.empty(R, h, dtype=self.act, device=self.dev)
        dgate_rows = torch.empty(R, device=self.dev)
        dA = gemm(g, w_d, cu_seqlens_m=c["cu"], A_idx=c["tok"], tuned=QUACK_TUNED) if quack else self._per_expert(g[c["tok"].long()], w_d, c["span"])
        C.dswiglu(H, dA, c["gate_rows"], dH, Ag, dgate_rows)
        del dA, Ag
        dX = gemm(dH, w_gu.mT, cu_seqlens_m=c["cu"], tuned=QUACK_TUNED) if quack else self._per_expert(dH, w_gu.mT, c["span"])
        del H, c["H"]
        dg = dgate_rows[c["rows"].long()]
        ds = (dg - (dg * c["gates"]).sum(-1, keepdim=True)) / c["ssum"] if cfg.gate_norm else dg
        dlog = ds * c["s_sel"] * (1 - c["s_sel"])
        dL = torch.zeros(N, cfg.n_expert, dtype=self.act, device=self.dev).scatter_(1, c["idx"], dlog.to(self.act))
        du = self._mm(dL, self.work["router"][l])
        K.combine(dX, c["rows"], None, du, du)
        self._toc("moe.bwd")
        return du

    @torch.no_grad()
    def weighted(self, tokens, targets, weight, scale, backward=True):
        """tokens, targets [B, T]; weight [B * T] fp32, or a function of the returned -log p giving it. Returns -log p(target) per position [B * T] (fp32) and, with
        backward, adds the gradient of scale * sum(weight * that) to the accumulators. self.docs as for FastModel."""
        cfg = self.cfg
        B, T = tokens.shape
        N, sb, nsub = B * T, cfg.block_sublayers, 2 * cfg.n_virtual
        self._alloc(B, T)
        tr = self.trunk
        tgt_flat = targets.reshape(-1)
        if self.profile:
            torch.cuda.synchronize()
            self._t = time.perf_counter()
        K.emb_rms(self.work["wte"], tokens.reshape(-1), tr[self.slot_b[0]], cfg.norm_eps)
        self._toc("embed")
        caches = []
        for sub in range(nsub):
            v, is_moe = sub // 2, sub % 2 == 1
            l = self.sched[v]
            n, j = sub // sb + 1, sub % sb + 1
            u = tr[self.slot_u[sub]]
            self._mix_fwd(sub, u)
            out = tr[self.slot_p[(n, j)]]
            add = tr[self.slot_p[(n, j - 1)]] if j > 1 else None
            if is_moe:
                self.route_v = v
                cache = self._moe_fwd(l, u, out, add)
                if not backward:
                    del cache["H"]
            elif cfg.is_kda(l):
                cache = self._kda_fwd(l, u, B, T, out, add)
            else:
                cache = self._attn_fwd(l, u, B, T, out, add, self.gvi[v])
            if backward:
                caches.append(cache)
            del cache
        x = tr[self.slot_u[nsub]]
        self._mix_fwd(nsub, x)
        head = self.work["lm_head"]
        logits = self._mm(x, head.t())
        nll = torch.empty(N, device=self.dev)
        C.cross_entropy_(logits, tgt_flat, nll)                 # logits <- softmax - onehot
        self._toc("lm")
        if not backward:
            return nll
        if callable(weight):                                     # the weights may depend on the log-probabilities (importance ratios)
            weight = weight(nll)
        logits.mul_(weight.to(self.act)[:, None])
        dx = self._mm(logits, head)
        del logits
        self._mix_bwd(nsub, dx, scale, store=True)
        del dx
        for sub in reversed(range(nsub)):
            v, is_moe = sub // 2, sub % 2 == 1
            l = self.sched[v]
            n = sub // sb + 1
            u, g = tr[self.slot_u[sub]], tr[self.slot_g[n]]
            cache = caches.pop()
            du = self._moe_bwd(l, u, g, cache) if is_moe else (self._kda_bwd if cfg.is_kda(l) else self._attn_bwd)(l, u, g, cache, B, T)
            del cache
            self._mix_bwd(sub, du, 1.0, store=False)
            del du
        return nll
