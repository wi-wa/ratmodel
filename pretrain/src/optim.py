"""Optimizer step with Muon on projection matrices and Adam on embeddings, gains, depth queries, attention scales and GQA value gates.

Every module's step and weight decay use lr * its knob (cfg.lr_attn_knob, lr_mlp_knob, lr_router_knob, lr_emb_knob,
lr_unemb_knob, lr_attnres_knob); cfg.lr_bias_knob multiplies the router selection-bias step. The per-head attention
scale (QK-norm) is an Adam parameter at the attention rate, without weight decay.
A KDA layer: its matrices (W_q, W_k, W_v, W_o, the two halves of the decay's and of the output gate's bottleneck, the
write logits) are Muon matrices, each on its own; its vectors (convolution taps, decay sharpness and bias, output gate
bias, output norm gain) are Adam parameters without weight decay. All of them at lr * cfg.lr_kda_knob.
lr itself is cfg.lr * (total_steps / steps_ref) ** steps_horizon * (batch_seqs / batch_ref) ** batch_horizon
(cfg.lr_scale): cfg.lr is the rate of a run of steps_ref steps of batch_ref rows; a longer run gets a smaller one when
steps_horizon is negative, a run with more rows per step a larger one when batch_horizon is positive.

fp32 master weights and gradient accumulators; bf16 momentum and Newton-Schulz; fp32 Frobenius norm.
"""
import math
import time
from collections import defaultdict
import torch
from . import kernels as K
from .ref_model import KDA_ADAM

NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315
ADAM = ("wte", "lm_head", "gains", "final", "qk_scale") + KDA_ADAM          # those a model has
MUON = ("w_qkv", "w_o", "w_gu", "w_d", "router", "kda_w", "kda_f2", "kda_g2", "mtp_in", "mtp_gu", "mtp_dn")
VALUE_GATES = ("w_vg", "w_qg")


def newton_schulz(X, steps):
    """Batched quintic iteration on X [n, a, b] with a <= b (iterates on the a x a Gram matrix)."""
    for _ in range(steps):
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=NS_B, alpha=NS_C)
        X = torch.baddbmm(X, B, X, beta=NS_A, alpha=1.0)
    return X


def orthogonalize(U, steps):
    """U [n, a, b] (any float dtype) -> bf16 orthogonalised update. Norm in fp32, iteration in bf16."""
    nrm = U.float().square().sum(dim=(1, 2), keepdim=True).sqrt()
    X = (U.float() / (nrm + 1e-15)).to(torch.bfloat16)
    return newton_schulz(X, steps)


def newton_schulz_tall(U, ss, steps, fast20=False):
    """U [n, r, c] bf16 with r >= c, ss [n] its fp32 squared Frobenius norm. Iterates on the c x c Gram matrix:
    X <- X (a I + b A + c A^2), A = X^T X, starting from X0 = U / |U|. The scaling of X0 is folded into the
    first iteration so U is never rescaled in memory."""
    inv2 = (1.0 / (ss + 1e-30)).view(-1, 1, 1)
    X = U
    for it in range(steps):
        A = torch.bmm(X.mT, X)
        if it == 0:
            if fast20:
                K.scale_gram_(A, inv2)
            else:
                A = (A.float() * inv2).to(torch.bfloat16)
        P = torch.baddbmm(A, A, A, beta=NS_B, alpha=NS_C)
        if it == 0 and fast20:
            K.scale_gram_(P, inv2.sqrt(), diagonal=NS_A)
        else:
            P.diagonal(dim1=-2, dim2=-1).add_(NS_A)
            if it == 0:
                P = (P.float() * inv2.sqrt()).to(torch.bfloat16)
        X = torch.bmm(X, P)
    return X


class Optimizer:
    def __init__(self, model, cfg, fused=True, own=None):
        self.fused = fused
        self.model, self.cfg = model, cfg
        # own (several GPUs, src/parallel.py): the layers whose Muon matrices this process steps, (first, end); the
        # others' are stepped by their owner and copied from it. Adam parameters and the router bias: every process.
        self.own = own or (0, cfg.n_layer)
        l0, l1 = self.own
        rng = lambda layers: [i for i, l in enumerate(layers) if l0 <= l < l1]
        gq, kq = rng(cfg.gqa_layers), rng(cfg.kda_layers)
        self.gr = (gq[0], gq[-1] + 1) if gq else (0, 0)          # this process's GQA layers, among those
        self.kr = (kq[0], kq[-1] + 1) if kq else (0, 0)          # its KDA layers
        self.sharded = self.own != (0, cfg.n_layer)
        m = model.master
        self.mom = {k: torch.zeros_like(m[k], dtype=torch.bfloat16) for k in MUON if k in m}
        self.adam = {k: (torch.zeros_like(m[k]), torch.zeros_like(m[k])) for k in ADAM + VALUE_GATES if k in m}
        self.step_idx = 0
        self.idle_skips = 0
        self.profile, self.prof, self._t = False, defaultdict(float), 0.0

    def _toc(self, name):
        if self.profile:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.prof[name] += now - self._t
            self._t = now

    def lr_at(self, s):
        cfg = self.cfg
        warm = min(1.0, (s + 1) / max(1, cfg.warmup_steps))
        if cfg.decay_start:             # a cooldown from decay_start down to lr_floor of the peak at total_steps
            f = min(1.0, max(0.0, (s - cfg.decay_start) / (cfg.total_steps - cfg.decay_start)))
            dec = cfg.lr_start - (cfg.lr_start - cfg.lr_floor) * f
        else:
            decay_steps = cfg.decay_frac * cfg.total_steps
            dec = min(1.0, (cfg.total_steps - s) / decay_steps) if decay_steps > 0 else 1.0
        return cfg.lr * cfg.lr_scale() * warm * dec       # lr_scale: the run's length and batch size (steps_horizon, batch_horizon)

    def bias_rate_at(self, s):
        cfg = self.cfg
        return cfg.bias_rate if s < (1.0 - cfg.bias_off_frac) * cfg.total_steps else 0.0

    # ---- Muon on a batch of matrices given in "rows <= cols" orientation
    def _muon(self, G, M, to_ns, from_ns, W, lr, active=None):
        """G fp32 accumulated gradient, M bf16 momentum, W fp32 master (all the stored layout). lr: a number, or a
        tensor [n, 1, 1] with one rate per matrix.
        to_ns/from_ns map the stored layout to [n, a, b] with a <= b and back. `active` [n_stored_dim0] masks
        whole experts out of the step (idle-expert guard)."""
        cfg = self.cfg
        mu = cfg.muon_momentum
        Mf = M.float().mul_(mu).add_(G)                    # M_t = mu M_{t-1} + G_t
        U = torch.add(G, Mf, alpha=mu)                     # Nesterov: mu M_t + G_t
        if active is not None:
            sel = active.view(-1, *([1] * (G.dim() - 1)))
            M.copy_(torch.where(sel, Mf, M.float()))
        else:
            M.copy_(Mf)
        del Mf
        X = to_ns(U)
        del U
        a, b = X.shape[-2], X.shape[-1]
        O = orthogonalize(X, cfg.ns_steps)
        O = from_ns(O)
        factor = 0.2 * math.sqrt(max(a, b))
        if active is not None:
            W.mul_(torch.where(sel, 1.0 - lr * cfg.weight_decay, 1.0))
            O = O * sel
        else:
            W.mul_(1.0 - lr * cfg.weight_decay)
        if torch.is_tensor(lr):
            W.sub_(O.float() * (lr * factor))
        else:
            W.add_(O, alpha=-lr * factor)

    @torch.no_grad()
    def step(self):
        cfg, model = self.cfg, self.model
        m, acc = model.master, model.acc
        s = self.step_idx
        lr = self.lr_at(s)
        L, E, d, h = cfg.n_layer, cfg.n_expert, cfg.d_model, cfg.d_expert
        l0, l1 = self.own
        (g0, g1), (k0, k1) = self.gr, self.kr
        stats = {}
        if self.profile:
            torch.cuda.synchronize()
            self._t = time.perf_counter()
        lr_attn, lr_mlp, lr_router = lr * cfg.lr_attn_knob, lr * cfg.lr_mlp_knob, lr * cfg.lr_router_knob
        lr_gate = lr_attn * cfg.lr_attn_gate_knob
        counts = model.counts                               # [L, E] token-visits in this step
        active = counts > 0
        idle = int((~active).sum().item())
        self.idle_skips += idle
        routed = counts[:, cfg.always_on:].float()          # load statistics and balancing: routed experts only
        mean = routed.mean(1, keepdim=True)
        stats["load_max_over_mean"] = (routed.max(1).values / mean[:, 0]).tolist()
        stats["load_frac_below_10pct"] = ((routed < 0.1 * mean).float().mean(1)).tolist()
        stats["idle_experts"] = idle

        # ---- experts: the momentum step per layer, Newton-Schulz for all layers of a matrix kind at once (two batched
        # products of L * E * n_par matrices instead of 2 L small ones: 29 Nov, 256 experts of 256)
        eo = getattr(self, "expert_off", 0)                 # expert sharding (src/parallel.py): master / momentum hold the own layers only
        grad_off = eo if model.expert_stream else 0
        if self.fused:
            decay, stp = 1.0 - lr_mlp * cfg.weight_decay, lr_mlp * 0.2 * math.sqrt(max(d, h))
            act = active.int().contiguous()
            for name, n_par in (("w_gu", 2), ("w_d", 1)):
                n = l1 - l0
                U = torch.empty(n, E * n_par, d, h, dtype=torch.bfloat16, device=counts.device)
                # fast20 overwrites every row on the next first micro. Keep G
                # read-only here, including on its owner, while computing momentum.
                ss = torch.cat([K.muon_prep(acc[name][l - grad_off], self.mom[name][l - eo],
                                            act[l], U[l - l0], cfg.muon_momentum, n_par,
                                            clear=not cfg.fast20) for l in range(l0, l1)])
                self._toc("expert.prep")
                O = newton_schulz_tall(U.view(n * E * n_par, d, h), ss, cfg.ns_steps, fast20=cfg.fast20).view(n, E * n_par, d, h)
                del U
                self._toc("expert.newton_schulz")
                for l in range(l0, l1):
                    K.muon_apply(O[l - l0], m[name][l - eo], model.work[name][l], act[l], decay, stp, n_par)
                if self.sharded and model.cfg.fast20:
                    from .parallel import publish
                    publish(model, name)
                self._toc("expert.apply")
                del O
        assert self.fused or not eo, "expert sharding needs the fused expert step"
        for l in (range(l0, l1) if not self.fused else ()):
            self._muon(acc["w_gu"][l], self.mom["w_gu"][l],
                       lambda U: U.view(E, d, h, 2).permute(3, 0, 2, 1).reshape(2 * E, h, d),
                       lambda O: O.view(2, E, h, d).permute(1, 3, 2, 0).reshape(E, d, 2 * h),
                       m["w_gu"][l], lr_mlp, active[l])
            self._muon(acc["w_d"][l], self.mom["w_d"][l], lambda U: U.transpose(1, 2).contiguous(),
                       lambda O: O.transpose(1, 2), m["w_d"][l], lr_mlp, active[l])
        # ---- attention: Q, K, V and O separately, batched over layers (every one stored [out, in])
        dk = cfg.kv_dim
        lr_kda = lr * cfg.lr_kda_knob
        same = lambda U: U
        flip = lambda U: U.transpose(1, 2)                  # [out, in] with more outputs than inputs: iterate on [in, out]
        G_, K_, L_ = slice(g0, g1), slice(k0, k1), slice(l0, l1)
        if "w_qkv" in m and g1 > g0:
            for sl in (slice(0, d), slice(d, d + dk), slice(d + dk, d + 2 * dk)):
                self._muon(acc["w_qkv"][G_, sl], self.mom["w_qkv"][G_, sl], same, same, m["w_qkv"][G_, sl], lr_attn)
        lr_o = torch.tensor([lr_kda if cfg.is_kda(l) else lr_attn for l in range(l0, l1)], device=counts.device).view(l1 - l0, 1, 1)
        self._muon(acc["w_o"][L_], self.mom["w_o"][L_], same, same, m["w_o"][L_], lr_o)
        if "kda_w" in m and k1 > k0:                        # KDA layers: the six matrices of the projection (those of one
            Lk, D = k1 - k0, cfg.kda_head_dim               # shape in one batch: W_q, W_k, W_v; f1, g1; b), then the two
            a = 0                                           # that widen the bottlenecks again
            for n, rows in ((3, d), (2, D), (1, cfg.n_kda_head)):
                sl = slice(a, a + n * rows)
                a += n * rows
                self._muon(acc["kda_w"][K_, sl], self.mom["kda_w"][K_, sl], lambda U, n=n, rows=rows: U.reshape(Lk * n, rows, d),
                           lambda O, n=n, rows=rows: O.reshape(Lk, n * rows, d), m["kda_w"][K_, sl], lr_kda)
            for name in ("kda_f2", "kda_g2"):
                self._muon(acc[name][K_], self.mom[name][K_], lambda U: flip(U).contiguous(), flip, m[name][K_], lr_kda)
        self._muon(acc["router"][L_], self.mom["router"][L_], lambda U: U, lambda O: O, m["router"][L_], lr_router)
        for name in ("mtp_in", "mtp_dn", "mtp_gu"):          # the MTP head (cfg.mtp): at the attention rate
            if name in m:
                tr = name == "mtp_gu"                       # [1, 2 h, d]: more rows than columns, iterate on its transpose
                self._muon(acc[name], self.mom[name], (lambda U: flip(U).contiguous()) if tr else same, flip if tr else same,
                           m[name], lr_attn)
        self._toc("attention+router muon")

        # ---- Adam group
        b1, b2 = cfg.adam_betas
        t = s + 1
        knob = dict(wte=cfg.lr_emb_knob, lm_head=cfg.lr_unemb_knob, gains=cfg.lr_attnres_knob, final=cfg.lr_attnres_knob,
                    qk_scale=cfg.lr_attn_knob, **{k: cfg.lr_kda_knob for k in KDA_ADAM})
        for name in self.adam:
            g, (m1, m2) = acc[name], self.adam[name]
            lr_m = lr_gate if name in VALUE_GATES else lr * knob[name]
            m1.mul_(b1).add_(g, alpha=1 - b1)
            m2.mul_(b2).addcmul_(g, g, value=1 - b2)
            upd = (m1 / (1 - b1 ** t)) / ((m2 / (1 - b2 ** t)).sqrt_().add_(cfg.adam_eps))
            if name in VALUE_GATES or name == "lm_head":    # (the input embedding: no decay)
                m[name].mul_(1.0 - lr_m * cfg.weight_decay)
            if name in ("gains", "final") and not cfg.norm_gain:
                upd[..., 0::2, :] = 0.0                     # rows of gains [L, 4, d] / final [2, d]: the pre-norm gains stay at 1
            m[name].add_(upd, alpha=-lr_m)

        self._toc("adam")
        # ---- QK-norm: the largest logit a head can reach is |scale| * sqrt(head_dim)
        temp = m["qk_scale"].abs() * math.sqrt(cfg.head_dim) if "qk_scale" in m else torch.zeros(1)     # [Lg, H]
        stats["qk_temp_max"], stats["qk_temp_mean"], stats["qk_temp_min"] = float(temp.max()), float(temp.mean()), float(temp.min())

        # ---- router selection bias: b <- b - gamma * sign(c - mean), over the routed experts
        rate = self.bias_rate_at(s) * cfg.lr_bias_knob
        if rate:
            model.bias[:, cfg.always_on:].sub_(rate * torch.sign(routed - mean))

        stats["lr"] = lr
        stats["loss"] = float(model.loss_sum.item()) / max(1, model.n_tokens)
        done = ("w_gu", "w_d") if self.fused else ()      # the fused kernels already wrote these
        if self.sharded:            # the other layers' weights come from their owners first (parallel.gather), then
            if model.cfg.fast20:
                model.reset_after_step()
            else:
                model.zero_grad()       # train.py refreshes the working copies of all
        else:
            model.refresh_derived(skip=done)
            if model.cfg.fast20:
                model.reset_after_step()
            else:
                model.zero_grad(skip=done)
        self._toc("bias, refresh, zero")
        self.step_idx += 1
        return stats
