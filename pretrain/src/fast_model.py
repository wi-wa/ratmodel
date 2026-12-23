"""Fast path: the spec's model with a hand-written forward/backward.

Layout differences from the reference (src/ref_model.py), chosen for the kernels:
  w_qkv [Lg, d + 2dk, d]   rows: W_q (d), W_k (dk), W_v (dk); dk = cfg.kv_dim (grouped-query attention). One GEMM;
                           Muon still treats the three separately. Lg: the grouped-query attention layers
                           (cfg.gqa_layers); qk_scale, w_vg and w_qg are stacked over them too
  kda_w [Lk, 3d + 2D + Hd, d]   the KDA layers (cfg.kda_layers): rows W_q, W_k, W_v (d each), the inputs of the decay's
                           and the output gate's bottleneck (D = cfg.kda_head_dim each), the write logits (Hd heads).
                           One GEMM; Muon treats the six separately. kda_f2, kda_g2 [Lk, d, D], and the Adam ones:
                           kda_conv [Lk, 3d, taps], kda_alog [Lk, Hd], kda_dt, kda_gb [Lk, d], kda_on [Lk, D]
  w_o   [L, d, d]          every layer
  w_gu  [L, E, d, 2h]      [in, out] per expert; gate and up columns interleaved (gate = even, up = odd)
  w_d   [L, E, d, h]
  router [L, E, d], final [2, d], wte / lm_head [V, d], qk_scale [Lg, H]
  gains [Lv, 4, d]         one per layer pass (Lv = cfg.n_virtual; a looped layer has one per pass)
  w_vg  [Lg, Hk, d]        value gate, one row per key/value head (unless attn_gate=0)
  w_qg  [Lg, H, d]         query-side value gate, one row per query head (unless attn_qgate=0)

Precision: fp32 masters and gradient accumulators; bf16 working copies, activations and matmuls; fp32 norm
statistics, depth softmax, router scores, RoPE tables and loss.
"""
import os
import time
from collections import defaultdict
import torch
import torch.nn.functional as F

from . import kernels as K
from . import cuda_ext as C
from .ref_model import init_params, rope_tables, kda_inputs, kda_output, kda_scan, KDA_ADAM, PRE, QUERY, PIN_BIAS

MTP = ("mtp_in", "mtp_gu", "mtp_dn")      # the multi-token-prediction head (cfg.mtp): [1, d, 2d], [1, 2 h_mtp, d], [1, d, h_mtp]
MATRIX = ("w_qkv", "w_o", "w_gu", "w_d", "router", "w_vg", "w_qg", "kda_w", "kda_f2", "kda_g2")   # those a model has
KDA_ROWS = ("w_q", "w_k", "w_v", "kda_f1", "kda_g1", "kda_b")                  # the rows of kda_w, in this order


def kda_slices(cfg):
    """Where the six matrices of kda_w are: {name: slice of its rows}."""
    d, D = cfg.d_model, cfg.kda_head_dim
    out, a = {}, 0
    for name, n in zip(KDA_ROWS, (d, d, d, D, D, cfg.n_kda_head)):
        out[name] = slice(a, a + n)
        a += n
    return out


def ref_to_fast(P, cfg):
    """Reference parameter dict -> fast layout (fp32 tensors, stacked over layers)."""
    L, h = cfg.n_layer, cfg.d_expert
    G, Kd = cfg.gqa_layers, cfg.kda_layers
    st = lambda name, layers=range(L): torch.stack([P[f"{name}.{l}"] for l in layers])
    gu = st("w_gu")                                              # [L, E, 2h, d]
    w_gu = torch.empty(L, cfg.n_expert, cfg.d_model, 2 * h, dtype=gu.dtype, device=gu.device)
    w_gu[..., 0::2] = gu[:, :, :h, :].transpose(-1, -2)
    w_gu[..., 1::2] = gu[:, :, h:, :].transpose(-1, -2)
    out = {"wte": P["wte"].clone(), "lm_head": P["lm_head"].clone(), "w_o": st("w_o"), "w_gu": w_gu, "w_d": st("w_d"),
           "router": st("router"), "gains": st("gains", range(cfg.n_virtual)), "final": P["final"].clone()}
    if G:
        out["w_qkv"] = torch.cat([st("w_q", G), st("w_k", G), st("w_v", G)], 1)
        out["qk_scale"] = st("qk_scale", G)
        if cfg.attn_gate:
            out["w_vg"] = st("w_vg", G)
        if cfg.attn_qgate:
            out["w_qg"] = st("w_qg", G)
    if Kd:
        out["kda_w"] = torch.cat([st(n, Kd) for n in KDA_ROWS], 1)
        for n in ("kda_f2", "kda_g2") + KDA_ADAM:
            out[n] = st(n, Kd)
    return out


def fast_to_ref(Fp, cfg):
    """Fast layout -> reference names (used to compare gradients)."""
    L, h, d, dk = cfg.n_layer, cfg.d_expert, cfg.d_model, cfg.kv_dim
    P = {"wte": Fp["wte"], "lm_head": Fp["lm_head"], "final": Fp["final"]}
    for i, l in enumerate(cfg.gqa_layers):
        P[f"w_q.{l}"], P[f"w_k.{l}"], P[f"w_v.{l}"] = Fp["w_qkv"][i, :d], Fp["w_qkv"][i, d:d + dk], Fp["w_qkv"][i, d + dk:]
        P[f"qk_scale.{l}"] = Fp["qk_scale"][i]
        if cfg.attn_gate:
            P[f"w_vg.{l}"] = Fp["w_vg"][i]
        if cfg.attn_qgate:
            P[f"w_qg.{l}"] = Fp["w_qg"][i]
    for i, l in enumerate(cfg.kda_layers):
        for n, sl in kda_slices(cfg).items():
            P[f"{n}.{l}"] = Fp["kda_w"][i, sl]
        for n in ("kda_f2", "kda_g2") + KDA_ADAM:
            P[f"{n}.{l}"] = Fp[n][i]
    for l in range(L):
        P[f"w_o.{l}"] = Fp["w_o"][l]
        gu = Fp["w_gu"][l]
        P[f"w_gu.{l}"] = torch.cat([gu[..., 0::2].transpose(-1, -2), gu[..., 1::2].transpose(-1, -2)], 1)
        P[f"w_d.{l}"], P[f"router.{l}"] = Fp["w_d"][l], Fp["router"][l]
    for v in range(cfg.n_virtual):
        P[f"gains.{v}"] = Fp["gains"][v]
    return P


QUACK_TUNED = os.environ.get("MOE_QUACK_TUNED", "1") == "1"   # quack's autotuning of its GEMMs: 5% faster steps at the
                                                              # main widths, 1.5 min of tuning at a run's start (29 Nov); MOE_QUACK_TUNED=0: off


class FastModel:
    paired_gates = False
    prefetch_kda = False
    main_ce = None

    def __init__(self, cfg, device="cuda", seed=0, act=torch.bfloat16, moe_backend=None, attn_backend=None, params=None,
                 kda_backend=None):
        self.cfg, self.dev, self.act = cfg, device, act
        # The two libraries of the fast path have no kernels for GPUs older than Hopper (quack: no GEMM; FlashAttention-4:
        # no backward). There (birget's A100), and in the fp32 tests, plain PyTorch does that part:
        #   moe_backend   the expert layers' grouped matrix products: "quack", or "torch", one cuBLAS product per expert
        #   attn_backend  "fa4", or "sdpa": torch's scaled_dot_product_attention with autograd
        hopper = torch.cuda.get_device_capability()[0] >= 9
        self.moe_backend = moe_backend or ("quack" if hopper else "torch")
        self.attn_backend = attn_backend or ("fa4" if hopper else "sdpa")
        #   kda_backend   "cuda": a KDA layer by the kernels of src/cuda/kda.cu (bf16, the main widths and the tests'), or
        #                 "torch": in PyTorch with autograd, the recurrence a token at a time (what the kernels are
        #                 tested against, and the fp32 tests)
        self.kda_backend = kda_backend or ("cuda" if act == torch.bfloat16 and cfg.kda_head_dim in (32, 64, 128) and cfg.d_model in (768, 1024, 1280, 128)
                                           and cfg.kda_conv == 4 else "torch")
        self.track_gate_stats = True   # train.py enables reductions for the micro-batch used by mix_stats
        L, d = cfg.n_layer, cfg.d_model
        self.gi = {l: i for i, l in enumerate(cfg.gqa_layers)}       # a layer's place among the layers of its kind
        self.ki = {l: i for i, l in enumerate(cfg.kda_layers)}
        Lg, Lk = len(self.gi), len(self.ki)
        self.sched = cfg.schedule                                    # the layer of every layer pass (a loop repeats some)
        self.first_v = {l: self.sched.index(l) for l in range(L)}    # a layer's first pass: its gradient is complete once
        self.expert_stream = None
        self.layer_done = None                                       # the backward is through it; layer_done(l) is called
        # documents packed into a row (scripts/sft.py; None: a row is one sequence): dict(rs = uint8 [N / 16], 1 at the
        # 16-token chunks where a document begins; cu = int32 [documents + 1], their starts in the flattened rows and N;
        # maxlen). Documents begin at chunk boundaries. KDA: no state or filter history crosses into a document;
        # attention: each document attends only to itself (FlashAttention-4's variable-length mode).
        self.docs = None
                                                                     # then (several GPUs: start summing it, src/parallel.py)
        gp = [v for v, l in enumerate(self.sched) if not cfg.is_kda(l)]
        self.gvi = {v: i for i, v in enumerate(gp)}                  # a GQA pass's place among the GQA passes (its QK-norm
                                                                     # statistics are kept per pass, for the backward)
        if params is None:
            params = ref_to_fast(init_params(cfg, device="cpu", seed=seed), cfg)
        self.master = {k: v.to(device=device, dtype=torch.float32).contiguous() for k, v in params.items()}
        if cfg.mtp and "mtp_in" not in self.master:
            hm = cfg.mtp_hidden or 2 * d
            gm = torch.Generator(device="cpu").manual_seed(seed + 7919)
            nrm = lambda *sh: (torch.randn(*sh, generator=gm) * cfg.init_std).to(device)
            self.master.update(mtp_in=nrm(1, d, 2 * d), mtp_gu=nrm(1, 2 * hm, d), mtp_dn=nrm(1, d, hm))
        self.acc = {k: torch.zeros_like(v) for k, v in self.master.items()}           # fp32 gradient accumulators
        self.work = {k: self.master[k].to(act) for k in ("wte", "lm_head") + MATRIX + MTP if k in self.master}   # bf16 working copies
        self.vg_mean = torch.full((Lg, cfg.n_kv_head), 0.5, device=device)            # value gate over the tokens of the
        self.vg_std = torch.zeros(Lg, cfg.n_kv_head, device=device)                   # last micro-batch (tracking)
        self.qg_mean = torch.full((Lg, cfg.n_head), 0.5, device=device)               # the same for the query-side gate
        self.qg_std = torch.zeros(Lg, cfg.n_head, device=device)
        # KDA layers, per head over the tokens of the last micro-batch (tracking): mean write strength, mean decay per
        # token (over the head's key dimensions too), mean output gate (over its value dimensions too)
        self.kda_track = torch.zeros(Lk, 3, cfg.n_kda_head, device=device)
        self.bias = torch.zeros(L, cfg.n_expert, device=device)                        # router selection bias
        self.bias[:, :cfg.always_on] = PIN_BIAS                                        # always-on experts
        self.counts = torch.zeros(L, cfg.n_expert, dtype=torch.int64, device=device)   # expert load in this step
        self.loss_sum = torch.zeros((), device=device)
        self.n_tokens = 0
        self.mtp_loss_sum = torch.zeros((), device=device)      # the MTP head's loss (not in loss_sum)
        self.mtp_tokens = 0
        self.rp = 16                                                                   # rows per mix program
        self.profile, self.prof, self._t = False, defaultdict(float), 0.0
        # "cuda" (src/cuda/moek.cu, bf16 only) or "triton" for the mix / route / dswiglu kernels
        self.kern = "cuda" if act == torch.bfloat16 else "triton"
        self.split_on = 16             # expert weight gradients: the rows of an always-on expert (every token) are cut
        self._dw_tmp = {}              # into this many groups for the grouped GEMM and summed afterwards (0: one group)
        self._build_slots()
        self._N = None
        self.refresh_derived()

    def _mm(self, a, b, out=None, add=None):
        """a @ b (+ add) in the activation dtype (cuBLAS: measured faster than quack on the attention and router shapes)."""
        if add is None:
            return torch.mm(a, b, out=out) if out is not None else a @ b
        return torch.addmm(add, a, b, out=out)

    def _acc_mm(self, acc, a, b, alpha=1.0):
        """fp32 accumulator += alpha * a @ b."""
        acc.add_((a @ b).float(), alpha=alpha)

    def _toc(self, name):
        if self.profile:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.prof[name] += now - self._t
            self._t = now

    # ------------------------------------------------------------------ static tables
    def _build_slots(self):
        cfg = self.cfg
        nb, sb, nsub = cfg.n_blocks, cfg.block_sublayers, 2 * cfg.n_virtual
        self.slot_b = list(range(nb + 1))
        base_p = nb + 1
        self.slot_p = {}
        for n in range(1, nb + 1):
            for j in range(1, sb + 1):
                self.slot_p[(n, j)] = self.slot_b[n] if j == sb else base_p + (n - 1) * (sb - 1) + (j - 1)
        base_u = base_p + nb * (sb - 1)
        self.slot_u = [base_u + s for s in range(nsub + 1)]
        base_g = base_u + nsub + 1
        self.slot_g = [base_g + i for i in range(nb + 1)]
        self.n_slots = base_g + nb + 1
        src, grd, self.n_src = [], [], []
        self.src_c, self.grad_c = [], []
        for sub in range(nsub + 1):
            if sub < nsub:
                n, j = sub // sb + 1, sub % sb + 1
                s = [self.slot_b[i] for i in range(n)] + ([self.slot_p[(n, j - 1)]] if j > 1 else [])
                g = [self.slot_g[i] for i in range(n)] + ([self.slot_g[n]] if j > 1 else [])
            else:
                s, g = list(self.slot_b), list(self.slot_g)
            assert len(s) <= C.MIX_S, f"the depth-mix kernels are compiled for at most {C.MIX_S} sources (ALL_S in moek.cu)"
            self.n_src.append(len(s))
            self.src_c.append(C.slot_array(s))
            self.grad_c.append(C.slot_array(g))
            src.append(s + [0] * (C.MIX_MAX - len(s)))
            grd.append(g + [0] * (C.MIX_MAX - len(g)))
        self.src_slots = torch.tensor(src, dtype=torch.int64, device=self.dev)
        self.grad_slots = torch.tensor(grd, dtype=torch.int64, device=self.dev)

    def _alloc(self, B, T):
        cfg = self.cfg
        N = B * T
        if self._N == (B, T):
            return
        self._N = (B, T)
        self.trunk = torch.empty(self.n_slots, N, cfg.d_model, dtype=self.act, device=self.dev)
        nprog, nsub1 = N // self.rp, 2 * cfg.n_virtual + 1
        if self.kern == "cuda":
            self.sv_alpha = torch.empty(nsub1, N, C.MIX_MAX, device=self.dev)
            self.sv_rs = torch.empty(nsub1, N, C.MIX_MAX, device=self.dev)
            self.sv_lg = torch.empty(nsub1, N, C.MIX_MAX, device=self.dev)
            self.sv_rh = torch.empty(nsub1, N, device=self.dev)
            self.pgw = torch.empty(2, C.n_warps(N), cfg.d_model, device=self.dev)
            self.dgw = torch.zeros(nsub1, 2, cfg.d_model, device=self.dev)
        else:
            self.pg = torch.empty(nsub1, nprog, cfg.d_model, device=self.dev)
            self.pw = torch.empty(nsub1, nprog, cfg.d_model, device=self.dev)
        self.rq = torch.empty(len(self.gvi), N, cfg.n_head, device=self.dev)     # QK-norm: 1 / rms of q and of k,
        self.rk = torch.empty(len(self.gvi), N, cfg.n_kv_head, device=self.dev)  # per token and head (GQA passes)
        self.sq = torch.empty(N, cfg.n_head, device=self.dev)                # <dq', q'> per token and head (backward)
        self.sg = torch.empty(N, cfg.n_kv_head, device=self.dev)             # gradient of the value-gate logits (backward)
        self.cos, self.sin = [t.contiguous() for t in rope_tables(cfg, T, self.dev)]
        self.arange_r = torch.arange(N * cfg.top_k, dtype=torch.int32, device=self.dev)

    def refresh_derived(self, skip=()):
        """Recompute what depends on the master weights: working copies and the per-sublayer gain tables."""
        for k in self.work:
            if k not in skip:
                self.work[k].copy_(self.master[k])
        if "router" not in skip:
            # W = hi + mid + lo exactly, each piece bf16: u @ [hi|mid|lo] accumulated in fp32 gives fp32 logits
            r = self.master["router"]
            hi = r.to(torch.bfloat16)
            mid = (r - hi.float()).to(torch.bfloat16)
            lo = (r - hi.float() - mid.float()).to(torch.bfloat16)
            self.router3 = torch.cat([hi, mid, lo], 1).transpose(1, 2).contiguous()     # [L, d, 3E]
        if "kda_alog" in self.master:
            self.kda_ealog = self.master["kda_alog"].exp().contiguous()               # the decays' sharpness per head
        g, fin = self.master["gains"], self.master["final"]
        gs = g.view(self.cfg.n_virtual * 2, 2, -1)     # sublayer order: attn_v, moe_v (v: the layer pass)
        self.gain_tab = torch.cat([gs[:, PRE], fin[PRE][None]]).contiguous()
        self.wg_tab = torch.cat([gs[:, QUERY], fin[QUERY][None]]).contiguous()       # the depth query of every mix

    def zero_grad(self, skip=()):
        for k, v in self.acc.items():
            if k not in skip:
                v.zero_()
        self.counts.zero_()
        self.loss_sum.zero_()
        self.n_tokens = 0
        self.mtp_loss_sum.zero_()
        self.mtp_tokens = 0

    # ------------------------------------------------------------------ attention
    def _flash(self, q, k, v):
        # grouped-query attention without a kernel for it: the keys and values of head h // kv_ratio for query head h
        k, v = (t.transpose(1, 2).repeat_interleave(self.cfg.kv_ratio, 1) for t in (k, v))
        return F.scaled_dot_product_attention(q.transpose(1, 2), k, v, is_causal=True).transpose(1, 2)

    def _flex(self, q, k, v):
        # documents within a row without FlashAttention-4 (the A100): flex attention over the micro-batch's tokens as one
        # sequence, a query sees the keys of its own document up to itself (rows start a document too)
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        B, T, H, D = q.shape
        N, dc = B * T, self.docs
        if "bm" not in dc:
            mark = torch.zeros(N, dtype=torch.int32, device=q.device)
            mark[dc["cu"][:-1].long()] = 1
            mark[::T] = 1
            doc = torch.cumsum(mark, 0)
            dc["bm"] = create_block_mask(lambda b, h, i, j: (doc[i] == doc[j]) & (i >= j), None, None, N, N, device=q.device)
        if not hasattr(FastModel, "_flex_fn"):
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            FastModel._flex_fn = torch.compile(flex_attention)
        f = lambda t: t.reshape(1, N, t.shape[2], D).transpose(1, 2)
        o = FastModel._flex_fn(f(q), f(k), f(v), block_mask=dc["bm"], enable_gqa=True)
        return o.transpose(1, 2).reshape(B, T, H, D)

    def _attn_fwd(self, l, u, B, T, out, add, iv=None):
        cfg = self.cfg
        N, d = B * T, cfg.d_model
        i = self.gi[l]
        iv = i if iv is None else iv                   # the pass's place among the GQA passes (QK-norm statistics)
        qkv = self._mm(u, self.work["w_qkv"][i].t())
        self._toc("attn.qkv_gemm")
        q = torch.empty(B, T, cfg.n_head, cfg.head_dim, dtype=self.act, device=self.dev)
        k = torch.empty(B, T, cfg.n_kv_head, cfg.head_dim, dtype=self.act, device=self.dev)
        v = torch.empty_like(k)
        gate = qg = None
        if cfg.attn_gate:       # value gate: sigmoid of one logit per token and key/value head, fp32
            if self.paired_gates and B == 4:
                gate, qg = self._gates_fwd(u, i)
            else:
                gate = torch.sigmoid(self._mm(u, self.work["w_vg"][i].t()).float())
            if self.track_gate_stats:
                self.vg_mean[i], self.vg_std[i] = gate.mean(0), gate.std(0)
        K.rope_fwd(qkv, self.cos, self.sin, self.master["qk_scale"][i], q, k, v, self.rq[iv], self.rk[iv], T, cfg, gate)
        del qkv
        self._toc("attn.rope")
        if self.attn_backend == "fa4" and self.docs is not None:
            from flash_attn.cute.interface import _flash_attn_fwd
            dc = self.docs
            o, lse = _flash_attn_fwd(q.view(N, cfg.n_head, -1), k.view(N, cfg.n_kv_head, -1), v.view(N, cfg.n_kv_head, -1),
                                     cu_seqlens_q=dc["cu"], cu_seqlens_k=dc["cu"], max_seqlen_q=dc["maxlen"], max_seqlen_k=dc["maxlen"],
                                     causal=True, return_lse=True)[:2]
            o = o.view(B, T, cfg.n_head, -1)
        elif self.attn_backend == "fa4":
            from flash_attn.cute.interface import _flash_attn_fwd
            o, lse = _flash_attn_fwd(q, k, v, causal=True, return_lse=True)[:2]       # (later versions return more values)
        else:
            lse = None
            q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
            with torch.enable_grad():
                o = self._flash(q, k, v) if self.docs is None else self._flex(q, k, v)
        self._toc("attn.flash_fwd")
        o2 = o.detach().reshape(N, d)
        if cfg.attn_qgate:      # query-side value gate: one sigmoid per token and query head, on what the head read
            if qg is None:
                qg = torch.sigmoid(self._mm(u, self.work["w_qg"][i].t()).float())           # [N, H] fp32
            if self.track_gate_stats:
                self.qg_mean[i], self.qg_std[i] = qg.mean(0), qg.std(0)
            if self.kern == "cuda":
                o2 = C.hgate(o2.contiguous(), qg, cfg.head_dim)
            else:
                o2 = (o2.view(N, cfg.n_head, cfg.head_dim).float() * qg[:, :, None]).to(self.act).view(N, d)
        self._mm(o2, self.work["w_o"][l].t(), out=out, add=add)
        self._toc("attn.out_gemm")
        return (q, k, v, o, lse, gate, qg, o2, iv)

    def _attn_bwd(self, l, u, g, cache, B, T):
        cfg = self.cfg
        N, d = B * T, cfg.d_model
        i = self.gi[l]
        q, k, v, o, lse, gate, qg, o2, iv = cache
        self._acc_mm(self.acc["w_o"][l], g.t(), o2)           # W_o read o2: the heads, gated if there is a query-side gate
        do = self._mm(g, self.work["w_o"][l])
        if qg is not None:      # the gate's logit and the head each get their part
            oh = o.detach().reshape(N, d)
            if self.kern == "cuda":
                do, dlq = C.hgate_bwd(do, oh.contiguous(), qg, cfg.head_dim)
                dlq = dlq.to(self.act)
            else:
                oh, doh = oh.view(N, cfg.n_head, cfg.head_dim).float(), do.view(N, cfg.n_head, cfg.head_dim).float()
                dlq = ((doh * oh).sum(-1) * qg * (1 - qg)).to(self.act)                 # [N, H] gradient of the gate logits
                do = (doh * qg[:, :, None]).to(self.act)
                del oh, doh
        do = do.view(B, T, cfg.n_head, cfg.head_dim)
        self._toc("attn.out_bwd")
        if self.attn_backend == "fa4" and self.docs is not None:
            from flash_attn.cute.interface import _flash_attn_bwd
            dc, Hq, Hk = self.docs, cfg.n_head, cfg.n_kv_head
            dq, dk, dv = _flash_attn_bwd(q.view(N, Hq, -1), k.view(N, Hk, -1), v.view(N, Hk, -1), o.view(N, Hq, -1), do.reshape(N, Hq, -1), lse,
                                         cu_seqlens_q=dc["cu"], cu_seqlens_k=dc["cu"], max_seqlen_q=dc["maxlen"], max_seqlen_k=dc["maxlen"],
                                         causal=True)[:3]
            dq, dk, dv = dq.view(B, T, Hq, -1), dk.view(B, T, Hk, -1), dv.view(B, T, Hk, -1)
        elif self.attn_backend == "fa4":
            from flash_attn.cute.interface import _flash_attn_bwd
            dq, dk, dv = _flash_attn_bwd(q, k, v, o, do, lse, causal=True)[:3]
        else:
            # with grouped-query attention autograd hands back the gradients of k and v as transposed views: the
            # kernels read plain [B, T, heads, D] memory
            dq, dk, dv = (t.contiguous() for t in torch.autograd.grad(o, (q, k, v), do))
        self._toc("attn.flash_bwd")
        dqkv = torch.empty(N, d + 2 * cfg.kv_dim, dtype=self.act, device=self.dev)
        tq = self.master["qk_scale"][i]
        K.rope_bwd(dq, dk, dv, q.detach(), k.detach(), self.rq[iv], self.rk[iv], tq, self.cos, self.sin, dqkv, self.sq, T, cfg,
                   gate, v.detach(), self.sg)
        self.acc["qk_scale"][i] += self.sq.sum(0) / torch.where(tq.abs() < 1e-6, torch.full_like(tq, 1e-6), tq)
        self._toc("attn.rope_bwd")
        self._acc_mm(self.acc["w_qkv"][i], dqkv.t(), u)
        du = self._mm(dqkv, self.work["w_qkv"][i])
        if self.paired_gates and B == 4:
            self._gates_bwd(u, du, i, self.sg.to(self.act), dlq)
            self._toc("attn.qkv_bwd")
            return du
        if gate is not None:
            dl = self.sg.to(self.act)                                         # [N, Hk] gradient of the gate logits
            self._acc_mm(self.acc["w_vg"][i], dl.t(), u)
            du = self._mm(dl, self.work["w_vg"][i], add=du)
        if qg is not None:
            self._acc_mm(self.acc["w_qg"][i], dlq.t(), u)
            du = self._mm(dlq, self.work["w_qg"][i], add=du)
        self._toc("attn.qkv_bwd")
        return du

    # ------------------------------------------------------------------ Kimi Delta Attention
    def _kda_parts(self, i, P, B, T, f2, g2, par):
        """A KDA layer's projections P -> what its recurrence reads (q, k, v, log decays, write
        strengths: src/ref_model.py kda_inputs) and the output gate's logits. par: the layer's Adam parameters, in the
        order of KDA_ADAM."""
        cfg = self.cfg
        d, D = cfg.d_model, cfg.kda_head_dim
        pq, pk, pv, f1, g1, b = P.split((d, d, d, D, D, cfg.n_kda_head), 1)
        return kda_inputs(cfg, (pq, pk, pv, f1 @ f2.t(), b), par[0], par[1], par[2], self.act, (B, T)), g1 @ g2.t()

    def _kda_leaves(self, i):
        m = self.master
        return [self.work["kda_f2"][i], self.work["kda_g2"][i]] + [m[n][i] for n in KDA_ADAM]

    def _kda_project(self, u, i):
        W, d = self.work["kda_w"][i], self.cfg.d_model
        return self._mm(u, W[:3 * d].t()), self._mm(u, W[3 * d:].t())

    def _kda_fwd(self, l, u, B, T, out, add):
        cfg, m = self.cfg, self.master
        i, N, d, Hd, D = self.ki[l], B * T, cfg.d_model, cfg.n_kda_head, cfg.kda_head_dim
        if self.kda_backend == "torch":
            assert self.docs is None, "documents within a row need the KDA kernels"
            P = self._mm(u, self.work["kda_w"][i].t())                     # [N, 3d + 2D + Hd]
            f2, g2, *par = self._kda_leaves(i)
            (q, k, v, g, beta), gl = self._kda_parts(i, P, B, T, f2, g2, par)
            y = kda_output(cfg, kda_scan(q, k, v, g, beta)[0], gl, par[3], par[4]).to(self.act)
            if self.track_gate_stats:
                gate = torch.sigmoid(gl.float() + par[3])
            self._mm(y, self.work["w_o"][l].t(), out=out, add=add)
            kept = (y,)
        else:
            assert T % 16 == 0, "the KDA kernels take rows of a multiple of 16 tokens"
            QKV, SM = self._kda_project(u, i)
            F = self._mm(SM[:, :D].contiguous(), self.work["kda_f2"][i].t())
            GLG = self._mm(SM[:, D:2 * D].contiguous(), self.work["kda_g2"][i].t())
            self._toc("kda.proj_gemm")
            qb, kb, kt, v, gamc, beta, rq, rk, o, uu, ck, ro, y = self._kda_inner(i, QKV, F, SM, GLG, T)
            self._mm(y, self.work["w_o"][l].t(), out=out, add=add)
            self._toc("kda.out_gemm")
            if cfg.recompute:
                restart = ck if self._segment_span(B, T) else None
                kept = (None if cfg.recompute_qkv else (QKV, SM), restart)
            else:
                kept = (QKV, SM, F, GLG, qb, kb, kt, gamc, beta, rq, rk, o, uu, ck, ro, y)
            if self.track_gate_stats:  # the decay per token: the 16th root of a chunk's
                g = gamc.log() / 16
                gate = torch.sigmoid(GLG.float() + m["kda_gb"][i])
        if self.track_gate_stats:
            self.kda_track[i, 0] = beta.reshape(-1, Hd).mean(0)
            self.kda_track[i, 1] = g.exp().reshape(-1, Hd, D).mean((0, 2))
            self.kda_track[i, 2] = gate.view(-1, Hd, D).mean((0, 2))
        return kept

    def _segment_span(self, B, T):
        cfg = self.cfg
        n = cfg.kda_segments
        if not n or not cfg.recompute or cfg.kda_head_dim != 128:
            return 0
        if n < 0:
            n = max(1, 128 // (B * cfg.n_kda_head))
        return (T // 16 + n - 1) // n

    def _kda_inner(self, i, QKV, F, SM, GLG, T, restart=None):
        """A KDA layer from its projections to the input of W_o (kernels): the recurrence's inputs, the recurrence (o,
        uu and the state at every chunk, ck), the gated output norm (y, ro)."""
        cfg, m, D = self.cfg, self.master, self.cfg.kda_head_dim
        rs = None if self.docs is None else self.docs["rs"]
        qb, kb, kt, v, gamc, beta, rq, rk = C.kda_prep(QKV, F, SM, 2 * D, m["kda_conv"][i], self.kda_ealog[i], m["kda_dt"][i], T, D,
                                                        cfg.kda_floor, cfg.norm_eps, rs=rs)
        self._toc("kda.inputs")
        span = self._segment_span(QKV.shape[0] // T, T)
        if span:
            o, uu, ck = C.kda_segment_fwd(qb, kb, kt, v, gamc, beta, T, span, rs, restart)
        else:
            o, uu, ck = C.kda_fwd(qb, kb, kt, v, gamc, beta, T, D, rs=rs)
        self._toc("kda.recurrence")
        y, ro = C.kda_out(o, GLG, m["kda_gb"][i], m["kda_on"][i], D, cfg.norm_eps)
        self._toc("kda.output")
        return qb, kb, kt, v, gamc, beta, rq, rk, o, uu, ck, ro, y

    def _kda_bwd(self, l, u, g, cache, B, T):
        cfg, m = self.cfg, self.master
        i, N, d, Hd, D = self.ki[l], B * T, cfg.d_model, cfg.n_kda_head, cfg.kda_head_dim
        if self.kda_backend != "torch" and cfg.recompute:
            projections, restart = cache
            QKV, SM = self._kda_project(u, i) if projections is None else projections
            D_ = cfg.kda_head_dim
            F = self._mm(SM[:, :D_].contiguous(), self.work["kda_f2"][i].t())
            GLG = self._mm(SM[:, D_:2 * D_].contiguous(), self.work["kda_g2"][i].t())
            qb, kb, kt, _, gamc, beta, rq, rk, o, uu, ck, ro, y = self._kda_inner(i, QKV, F, SM, GLG, T, restart)
            self._toc("kda.recompute")
            cache = (QKV, SM, F, GLG, qb, kb, kt, gamc, beta, rq, rk, o, uu, ck, ro, y)
        y = cache[-1]
        self._acc_mm(self.acc["w_o"][l], g.t(), y)
        dy = self._mm(g, self.work["w_o"][l])
        self._toc("kda.out_bwd")
        if self.kda_backend == "torch":
            # what lies between the projections and W_o runs again here, now with autograd
            P, f2, g2, *par = [t.detach().clone().requires_grad_(True) for t in [self._mm(u, self.work["kda_w"][i].t())] + self._kda_leaves(i)]
            with torch.enable_grad():
                (q, k, v, dec, beta), gl = self._kda_parts(i, P, B, T, f2, g2, par)
                y2 = kda_output(cfg, kda_scan(q, k, v, dec, beta)[0], gl, par[3], par[4]).to(self.act)
                dP, df2, dg2, *dpar = torch.autograd.grad(y2, [P, f2, g2] + par, dy)
            del y2, q, k, v, dec, beta, gl
            self.acc["kda_f2"][i] += df2.float()
            self.acc["kda_g2"][i] += dg2.float()
            for n, t in zip(KDA_ADAM, dpar):
                self.acc[n][i] += t
            self._acc_mm(self.acc["kda_w"][i], dP.t(), u)
            return self._mm(dP, self.work["kda_w"][i])
        QKV, SM, F, GLG, qb, kb, kt, gamc, beta, rq, rk, o, uu, ck, ro, _ = cache
        W, f2, g2 = self.work["kda_w"][i], self.work["kda_f2"][i], self.work["kda_g2"][i]
        f1, g1 = SM[:, :D].contiguous(), SM[:, D:2 * D].contiguous()
        do, dgl, dgb, don = C.kda_out_bwd(dy, o, GLG, ro, m["kda_gb"][i], m["kda_on"][i], D)
        self._toc("kda.output_bwd")
        rs = None if self.docs is None else self.docs["rs"]
        dqb, dkb, dkt, dv, dbeta, hc = C.kda_bwd(qb, kb, kt, gamc, beta, uu, ck, do, T, D, rs=rs, span=self._segment_span(B, T))
        self._toc("kda.recurrence_bwd")
        dQKV, dF, dbl, dtaps, ddt, dalog = C.kda_prep_bwd(QKV, F, rq, rk, beta, gamc, dqb, dkb, dkt, dv, hc, dbeta, m["kda_conv"][i],
                                                          self.kda_ealog[i], m["kda_dt"][i], T, D, cfg.kda_floor, rs=rs)
        for n, t in zip(KDA_ADAM, (dtaps, dalog, ddt, dgb, don)):
            self.acc[n][i] += t
        self._toc("kda.inputs_bwd")
        self._acc_mm(self.acc["kda_f2"][i], dF.t(), f1)
        self._acc_mm(self.acc["kda_g2"][i], dgl.t(), g1)
        dSM = torch.cat([self._mm(dF, f2), self._mm(dgl, g2), dbl.to(self.act)], 1)
        self._acc_mm(self.acc["kda_w"][i][:3 * d], dQKV.t(), u)
        self._acc_mm(self.acc["kda_w"][i][3 * d:], dSM.t(), u)
        du = self._mm(dSM, W[3 * d:], add=self._mm(dQKV, W[:3 * d]))
        self._toc("kda.proj_bwd")
        return du

    # ------------------------------------------------------------------ mixture of experts
    def _route(self, l, u):
        """fp32 scores -> biased top-k -> gates; rows sorted by expert."""
        cfg = self.cfg
        k, E = cfg.top_k, cfg.n_expert
        if self.kern == "cuda" and self.moe_backend == "quack":      # exact fp32 logits from three bf16 pieces of the
            from quack.gemm_interface import gemm                    # router weights (tensor cores): [N, 3E]
            logits = torch.mm(u, self.router3[l], out_dtype=torch.float32)     # cuBLAS: 0.19 ms against quack's 0.27 (29 Nov)
        else:
            logits = u.float() @ self.master["router"][l].t()
        self._toc("moe.route.logits")
        idx, s_sel, ssum = (C.route if self.kern == "cuda" else K.route)(logits, self.bias[l], k)   # idx int32
        self._toc("moe.route.topk")
        gates = s_sel / ssum if cfg.gate_norm else s_sel          # gate_norm=0: plain sigmoid gates
        flat = idx.reshape(-1)
        _, perm = torch.sort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E)
        self.counts[l] += counts
        cu = torch.zeros(E + 1, dtype=torch.int32, device=self.dev)
        cu[1:] = counts.cumsum(0)
        tok = torch.div(perm, k, rounding_mode="floor").int()                  # token of each sorted row
        rows = torch.empty_like(self.arange_r)
        rows[perm] = self.arange_r                                             # row of assignment (t, j)
        gate_rows = gates.reshape(-1)[perm]
        return dict(idx=idx.long(), s_sel=s_sel, ssum=ssum, gates=gates, cu=cu, tok=tok, rows=rows.view(-1, k),
                    gate_rows=gate_rows)

    def _gated(self, u, w_gu, c):
        # Replay the same grouped product with the original routing permutation.
        from quack.gemm_interface import gemm_gated
        R, h = c["tok"].shape[0], self.cfg.d_expert
        H = torch.empty(R, 2 * h, dtype=self.act, device=self.dev)
        A = torch.empty(R, h, dtype=self.act, device=self.dev)
        gemm_gated(u, w_gu, activation="swiglu", preact_out=H, postact_out=A,
                   cu_seqlens_m=c["cu"], A_idx=c["tok"], tuned=QUACK_TUNED)
        return H, A

    def _moe_fwd(self, l, u, out, add):
        cfg = self.cfg
        c = self._route(l, u)
        self._toc("moe.route.sort")
        w_gu, w_d = self.work["w_gu"][l], self.work["w_d"][l]
        R, h = c["tok"].shape[0], cfg.d_expert
        if self.moe_backend == "quack":
            from quack.gemm_interface import gemm
            H, A = self._gated(u, w_gu, c)
            self._toc("moe.gemm_gated")
            Y = gemm(A, w_d.mT, cu_seqlens_m=c["cu"], tuned=QUACK_TUNED)
            self._toc("moe.gemm_down")
        else:
            c["span"] = list(zip(c["cu"][:-1].tolist(), c["cu"][1:].tolist()))       # the rows of every expert
            H = self._per_expert(u[c["tok"].long()], w_gu, c["span"])
            if self.kern == "cuda":
                A = torch.empty(R, h, dtype=self.act, device=self.dev)
                C.swiglu(H, A)
            else:
                A = (F.silu(H[:, 0::2].float()) * H[:, 1::2].float()).to(self.act)
            Y = self._per_expert(A, w_d.mT, c["span"])
        K.combine(Y, c["rows"], c["gates"], add, out)
        self._toc("moe.combine")
        c["H"] = H
        return c

    def _per_expert(self, a, w, span):
        """out[rows of e] = a[rows of e] @ w[e] for every expert e: the grouped product without quack."""
        out = torch.empty(a.shape[0], w.shape[2], dtype=a.dtype, device=self.dev)
        for e, (i, j) in enumerate(span):
            if j > i:
                torch.mm(a[i:j], w[e], out=out[i:j])
        return out

    def _acc_dw(self, a_t, b, acc, c):
        """acc[e] += a_t[:, tokens of e] @ b[rows of e] for every expert e (b's rows are sorted by expert).

        An always-on expert has every token, 16 times the rows of a routed expert, and the grouped GEMM works through
        one group with one block per output tile. So its rows go in as split_on groups of equal size, into a scratch
        output per group, and the groups are summed into acc afterwards."""
        from quack.gemm_interface import gemm_add_inplace
        cu, tok, on, S = c["cu"], c["tok"], self.cfg.always_on, self.split_on
        N = a_t.shape[1]
        if not (on and S) or N % S:
            gemm_add_inplace(a_t, b, acc, cu_seqlens_k=cu, A_idx=tok, tuned=QUACK_TUNED)
            return
        n0 = on * N                                               # rows of the always-on experts: the first ones
        key = (N, acc.shape[1], acc.shape[2])
        if key not in self._dw_tmp:
            self._dw_tmp[key] = (torch.zeros(on * S, acc.shape[1], acc.shape[2], device=self.dev),
                                 torch.arange(0, n0 + 1, N // S, dtype=torch.int32, device=self.dev))
        tmp, cu_on = self._dw_tmp[key]
        tmp.zero_()
        gemm_add_inplace(a_t, b[:n0], tmp, cu_seqlens_k=cu_on, A_idx=tok[:n0], tuned=QUACK_TUNED)
        acc[:on] += tmp.view(on, S, acc.shape[1], acc.shape[2]).sum(1)
        gemm_add_inplace(a_t, b[n0:], acc[on:], cu_seqlens_k=cu[on:] - n0, A_idx=tok[n0:], tuned=QUACK_TUNED)

    def _moe_bwd(self, l, u, g, c):
        cfg = self.cfg
        w_gu, w_d = self.work["w_gu"][l], self.work["w_d"][l]
        R, h, N = c["tok"].shape[0], cfg.d_expert, u.shape[0]
        H = c.pop("H")
        if H is None:
            H = self._gated(u, w_gu, c)[0]
            self._toc("moe.recompute")
        quack = self.moe_backend == "quack"
        if quack:
            from quack.gemm_interface import gemm
        else:
            span, gr = c["span"], g[c["tok"].long()]                           # d out for each row (ungated)
        dH = torch.empty(R, 2 * h, dtype=self.act, device=self.dev)
        Ag = torch.empty(R, h, dtype=self.act, device=self.dev)
        dgate_rows = torch.empty(R, device=self.dev)
        dA = gemm(g, w_d, cu_seqlens_m=c["cu"], A_idx=c["tok"], tuned=QUACK_TUNED) if quack else self._per_expert(gr, w_d, span)
        self._toc("moe.gemm_dA")
        (C.dswiglu if self.kern == "cuda" else K.dswiglu)(H, dA, c["gate_rows"], dH, Ag, dgate_rows)
        del dA
        self._toc("moe.dswiglu")
        if quack:
            stream = self.expert_stream
            dd, dgu = stream.acquire() if stream else (self.acc["w_d"][l], self.acc["w_gu"][l])
            self._acc_dw(g.mT, Ag, dd, c)
            self._toc("moe.dW_d")
            self._acc_dw(u.mT, dH, dgu, c)
            if stream:
                stream.send(l)
            self._toc("moe.dW_gu")
            dX = gemm(dH, w_gu.mT, cu_seqlens_m=c["cu"], tuned=QUACK_TUNED)
        else:
            X, b_d, b_gu = u[c["tok"].long()], torch.zeros_like(w_d), torch.zeros_like(w_gu)
            for e, (i, j) in enumerate(span):                                  # one product per expert and matrix; the
                if j > i:                                                      # fp32 accumulators take them all at once
                    torch.mm(gr[i:j].t(), Ag[i:j], out=b_d[e])
                    torch.mm(X[i:j].t(), dH[i:j], out=b_gu[e])
            self.acc["w_d"][l] += b_d.float()
            self.acc["w_gu"][l] += b_gu.float()
            self._toc("moe.dW")
            dX = self._per_expert(dH, w_gu.mT, span)
        self._toc("moe.dX")
        del H
        # router: gates = s_sel / sum(s_sel) (gate_norm=0: gates = s_sel), s = sigmoid(logit)
        dg = dgate_rows[c["rows"].long()]                                      # [N, k] fp32
        ds = (dg - (dg * c["gates"]).sum(-1, keepdim=True)) / c["ssum"] if cfg.gate_norm else dg
        dlog = ds * c["s_sel"] * (1 - c["s_sel"])
        dL = torch.zeros(N, cfg.n_expert, dtype=self.act, device=self.dev).scatter_(1, c["idx"], dlog.to(self.act))
        self._acc_mm(self.acc["router"][l], dL.t(), u)
        du = self._mm(dL, self.work["router"][l])
        self._toc("moe.router_bwd")
        K.combine(dX, c["rows"], None, du, du)
        self._toc("moe.combine_bwd")
        return du

    # ------------------------------------------------------------------ one micro-batch
    @torch.no_grad()
    def forward_backward(self, tokens, targets, n_step_tokens=None, backward=True, mask=None, mtp_valid=None):
        """Adds this micro-batch's gradient of (sum of token losses / n_step_tokens) to the accumulators.

        mask (bool, one per position, optional): positions that are False are padding and are left out of the loss.
        mtp_valid (bool, one per position; with cfg.mtp): positions whose token after next is in the same sequence (the
        MTP head is trained there; only in a training step)."""
        cfg = self.cfg
        B, T = tokens.shape
        N, sb, nsub = B * T, cfg.block_sublayers, 2 * cfg.n_virtual
        self._alloc(B, T)
        tr = self.trunk
        tok_flat = tokens.reshape(-1)
        tgt_flat = targets.reshape(-1)
        scale = 1.0 / (n_step_tokens or N)
        if self.profile:
            torch.cuda.synchronize()
            self._t = time.perf_counter()
        K.emb_rms(self.work["wte"], tok_flat, tr[self.slot_b[0]], cfg.norm_eps)      # unit-gain RMSNorm of each embedding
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
                cache = self._moe_fwd(l, u, out, add)
                if v < cfg.recompute_moe and self.moe_backend == "quack":
                    cache["H"] = None
            elif cfg.is_kda(l):
                cache = self._kda_fwd(l, u, B, T, out, add)
            else:
                cache = self._attn_fwd(l, u, B, T, out, add, self.gvi[v])
            if backward:
                if self.prefetch_kda and is_moe and cfg.is_kda(l):
                    # The expert backward can replay this layer's KDA
                    # inputs while it finishes the router gradient.
                    cache["kda"] = caches[-1]
                caches.append(cache)
            del cache
        x = tr[self.slot_u[nsub]]
        self._mix_fwd(nsub, x)
        head = self.work["lm_head"]
        logits = self._mm(x, head.t())
        self._toc("lm.gemm_fwd")
        loss = torch.empty(N, device=self.dev)
        ce = C.cross_entropy_ if (self.kern == "cuda" and cfg.vocab in (32768, 16384, 1024)) else K.cross_entropy_
        (self.main_ce or ce)(logits, tgt_flat, loss)                              # logits <- softmax - onehot
        if mask is not None:                                    # padding: no loss, no gradient
            pad = torch.nonzero(~mask).flatten()
            if pad.numel():
                loss.index_fill_(0, pad, 0.0)
                logits.index_fill_(0, pad, 0.0)
            N_scored = N - pad.numel()
        else:
            N_scored = N
        self.loss_sum += loss.sum()
        self._toc("lm.ce")
        self.n_tokens += N_scored
        if not backward:
            return
        self._acc_mm(self.acc["lm_head"], logits.t(), x, alpha=scale)
        dx = self._mm(logits, head)
        del logits
        self._toc("lm.gemm_bwd")
        if cfg.mtp and mtp_valid is not None:
            with torch.enable_grad():                           # (forward_backward runs under no_grad)
                self._mtp(x, tgt_flat, mtp_valid.reshape(-1), dx, scale)
            self._toc("mtp")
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
            if self.layer_done is not None and not is_moe and self.first_v[l] == v:
                self.layer_done(l)
        g0 = tr[self.slot_g[0]]
        d_emb = torch.empty_like(g0, dtype=torch.float32)
        K.emb_rms(self.work["wte"], tok_flat, d_emb, cfg.norm_eps, grad=g0)
        self.acc["wte"].index_add_(0, tok_flat, d_emb)
        self._toc("embed_bwd")
        # pre-norm gain and depth query gradients from the per-program partial sums
        if self.kern == "cuda":
            dgain, dwg = self.dgw[:, 0], self.dgw[:, 1]         # [2L+1, d]
        else:
            dgain, dwg = self.pg.sum(1), self.pw.sum(1)
        ag = self.acc["gains"].view(2 * cfg.n_virtual, 2, -1)
        ag[:, PRE] += dgain[:-1]
        ag[:, QUERY] += dwg[:-1]
        self.acc["final"][PRE] += dgain[-1]
        self.acc["final"][QUERY] += dwg[-1]
        self._toc("gain_grads")

    def _mtp(self, x, tgt, valid, dx, scale, chunk=4096):
        """The multi-token-prediction head (cfg.mtp), with autograd, a chunk of positions at a time: from the final hidden
        state x[t] (the unembedding's input) and the embedding of the next token tgt[t], the token after next tgt[t + 1].
        Adds its gradient (times mtp_weight) to dx (the unembedding input's gradient, not yet scaled) and, times
        scale, to the accumulators of its matrices, the shared unembedding and the embedding."""
        cfg = self.cfg
        eps, w = cfg.norm_eps, cfg.mtp_weight
        rms = lambda t: t * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + eps).to(t.dtype)
        P = {k: self.work[k].detach().requires_grad_() for k in MTP + ("lm_head", "wte")}
        t2 = torch.full_like(tgt, -100)
        t2[:-1] = tgt[1:]
        t2[~valid] = -100
        N = x.shape[0]
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            if not bool((t2[a:b] >= 0).any()):
                continue
            xs = x[a:b].detach().requires_grad_()
            e = rms(F.embedding(tgt[a:b], P["wte"]))
            h = torch.cat([rms(xs), e], -1) @ P["mtp_in"][0].t()
            g, u = (rms(h) @ P["mtp_gu"][0].t()).chunk(2, -1)
            h = h + (F.silu(g) * u) @ P["mtp_dn"][0].t()
            ce = F.cross_entropy((rms(h) @ P["lm_head"].t()).float(), t2[a:b], ignore_index=-100, reduction="sum")
            (ce * w).backward()
            dx[a:b] += xs.grad.to(dx.dtype)
            self.mtp_loss_sum += ce.detach()
        self.mtp_tokens += int((t2 >= 0).sum())
        for k, p in P.items():
            if p.grad is not None:
                self.acc[k].add_(p.grad.float().view_as(self.acc[k]), alpha=scale)

    def _mix_fwd(self, sub, out):
        if self.kern == "cuda":
            C.mix_fwd(self.trunk, self.src_c[sub], self.n_src[sub], self.wg_tab[sub], self.gain_tab[sub], out,
                      self.sv_alpha[sub], self.sv_rs[sub], self.sv_lg[sub], self.sv_rh[sub], self.cfg.norm_eps,
                      self.cfg.attnres_norm)
        else:
            K.mix_fwd(self.trunk, self.src_slots[sub], self.n_src[sub], self.wg_tab[sub], self.gain_tab[sub], out,
                      self.cfg.norm_eps, self.rp, self.cfg.attnres_norm)
        self._toc("mix_fwd")

    def _mix_bwd(self, sub, du, scale, store):
        if self.kern == "cuda":
            C.mix_bwd(self.trunk, self.src_c[sub], self.grad_c[sub], self.n_src[sub], du, self.wg_tab[sub],
                      self.gain_tab[sub], self.sv_alpha[sub], self.sv_rs[sub], self.sv_lg[sub], self.sv_rh[sub],
                      self.pgw[0], self.pgw[1], scale, store, self.cfg.attnres_norm)
            torch.sum(self.pgw, 1, out=self.dgw[sub])
        else:
            K.mix_bwd(self.trunk, self.src_slots[sub], self.grad_slots[sub], self.n_src[sub], du, self.wg_tab[sub],
                      self.gain_tab[sub], self.pg[sub], self.pw[sub], scale, self.cfg.norm_eps, self.rp, store,
                      self.cfg.attnres_norm)
        self._toc("mix_bwd")
