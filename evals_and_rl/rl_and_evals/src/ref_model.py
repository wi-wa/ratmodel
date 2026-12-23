"""Reference implementation of the spec in plain PyTorch with autograd.

It is the oracle the fast path (src/fast_model.py) is tested against: slow, memory hungry, easy to read.
Parameter layout (shared with the fast path):

  wte        [V, d]            input embedding            (Adam)
  lm_head    [V, d]            output embedding           (Adam)
  per grouped-query attention layer l (cfg.is_kda(l) says which kind a layer is):
    w_q, w_o [d, d], w_k, w_v [dk, d]   dk = cfg.kv_dim: grouped-query attention, n_head / kv_ratio key/value heads,
                               query head h reads key/value head h // kv_ratio   (Muon, each separately)
    qk_scale [H]               attention scale per head (QK-norm)                 (Adam)
    w_vg     [Hk, d]           value gate, one row per key/value head (unless attn_gate=0); starts at 0   (Muon)
    w_qg     [H, d]            query-side value gate, one row per query head (unless attn_qgate=0); starts at 0  (Muon)
  per KDA layer l (Kimi Delta Attention; Hd = cfg.n_kda_head heads of D = cfg.kda_head_dim):
    w_q, w_k, w_v, w_o [d, d]                                                     (Muon, each separately)
    kda_f1 [D, d], kda_f2 [d, D]   the decay's logits, through a bottleneck of D  (Muon)
    kda_g1 [D, d], kda_g2 [d, D]   the output gate's logits, the same way         (Muon)
    kda_b    [Hd, d]           write strength, one logit per head                 (Muon)
    kda_conv [3d, taps]        causal convolution along the row on q, k, v: one filter per channel; starts as the
                               identity (the last tap, the token's own, is 1)     (Adam)
    kda_alog [Hd], kda_dt [d]  decay: sharpness per head (log; starts at 0) and bias per key dimension (Adam)
    kda_gb   [d], kda_on [D]   output gate bias (starts at 0), gain of the output norm (starts at 1; one per value
                               dimension, the same for every head)                (Adam)
  per layer l:
    w_gu     [E, 2h, d]        gate rows [:h], up rows [h:]                       (Muon, per expert, gate and up apart)
    w_d      [E, d, h]         down projection                                    (Muon, per expert)
    router   [E, d]                                                               (Muon)
  per layer pass v (cfg.schedule: a looped layer runs once per pass, with the same weights):
    gains    [4, d]            rows: attn pre-norm gain, attn depth query,
                                     moe pre-norm gain,  moe depth query  (Adam)
  final      [2, d]            rows: final norm gain, final depth query (Adam)
  bias       [L, E]            router selection bias (not a parameter; set by the balance rule). The first
                               cfg.always_on experts of a layer hold PIN_BIAS: every token selects them.
"""
import math
import torch
import torch.nn.functional as F

PRE, QUERY = 0, 1
PIN_BIAS = 1.0e4      # selection bias of an always-on expert (sigmoid scores are below 1, so it is always selected)


def init_params(cfg, device="cpu", seed=0, dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    d, h, E, L = cfg.d_model, cfg.d_expert, cfg.n_expert, cfg.n_layer

    def normal(*shape, std=cfg.init_std):
        return (torch.randn(*shape, generator=g, dtype=torch.float32) * std).to(device=device, dtype=dtype)

    def out_proj(*shape):
        if cfg.zero_init_out:
            return torch.zeros(*shape, device=device, dtype=dtype)
        return normal(*shape, std=cfg.init_std / math.sqrt(2 * L))

    P = {"wte": normal(cfg.vocab, d, std=cfg.emb_std), "lm_head": normal(cfg.vocab, d)}
    for l in range(L):
        kda = cfg.is_kda(l)
        dk = d if kda else cfg.kv_dim
        P[f"w_q.{l}"] = normal(d, d)
        P[f"w_k.{l}"] = normal(dk, d)
        P[f"w_v.{l}"] = normal(dk, d)
        P[f"w_o.{l}"] = out_proj(d, d)
        if kda:
            Hd, D = cfg.n_kda_head, cfg.kda_head_dim
            for n, shape in (("f1", (D, d)), ("f2", (d, D)), ("g1", (D, d)), ("g2", (d, D)), ("b", (Hd, d))):
                P[f"kda_{n}.{l}"] = normal(*shape)
            conv = torch.zeros(3 * d, cfg.kda_conv)
            conv[:, -1] = 1.0
            # the decay bias as Kimi's code starts it: log decays per token spread from floor * 0.001 to floor * 0.1
            dt = torch.exp(torch.rand(d, generator=g) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            for n, t in (("conv", conv), ("alog", torch.zeros(Hd)), ("dt", dt + torch.log(-torch.expm1(-dt))),
                         ("gb", torch.zeros(d)), ("on", torch.ones(D))):
                P[f"kda_{n}.{l}"] = t.to(device=device, dtype=dtype)
        else:
            P[f"qk_scale.{l}"] = torch.full((cfg.n_head,), cfg.qk_scale_init, device=device, dtype=dtype)
        P[f"w_gu.{l}"] = normal(E, 2 * h, d)
        P[f"w_d.{l}"] = out_proj(E, d, h)
        P[f"router.{l}"] = normal(E, d)
    for v in range(cfg.n_virtual):   # every layer pass (a looped layer: one per pass) has its own gains and depth queries
        gains = torch.ones(4, d, device=device, dtype=dtype)
        gains[QUERY] = 0.0
        gains[2 + QUERY] = 0.0
        P[f"gains.{v}"] = gains
    final = torch.ones(2, d, device=device, dtype=dtype)
    final[QUERY] = 0.0
    P["final"] = final
    for l in cfg.gqa_layers:   # zero: every gate starts at 0.5, and the other weights start as they do without the gates
        if cfg.attn_gate:
            P[f"w_vg.{l}"] = torch.zeros(cfg.n_kv_head, d, device=device, dtype=dtype)
        if cfg.attn_qgate:
            P[f"w_qg.{l}"] = torch.zeros(cfg.n_head, d, device=device, dtype=dtype)
    return P


KDA_ADAM = ("kda_conv", "kda_alog", "kda_dt", "kda_gb", "kda_on")


def rope_tables(cfg, T, device):
    half = cfg.head_dim // 2
    inv = cfg.rope_base ** (-torch.arange(half, dtype=torch.float64) / half)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    return ang.cos().float().to(device), ang.sin().float().to(device)   # [T, half] fp32


def apply_rope(x, cos, sin):
    """x [B, T, H, D]; rotate the (first half, second half) pairs."""
    half = x.shape[-1] // 2
    a, b = x[..., :half].float(), x[..., half:].float()
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.cat([a * c - b * s, a * s + b * c], -1)


def rms_norm(x, gain, eps):
    xf = x.float()
    normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return normalized if gain is None else normalized * gain.float()


def token_embedding(table, tokens, cfg):
    """The first residual source: each token's embedding through unit-gain RMSNorm."""
    x = table[tokens.reshape(-1)]
    return rms_norm(x, None, cfg.norm_eps).to(x.dtype)


def qk_norm(q, k, scale, eps):
    """QK-norm: q and k [.., H, D] get unit rms per head (no gain); q also carries the head's learned scale [H].
    With the 1 / sqrt(D) of the attention, logits = scale * dot(q, k) / sqrt(D): within +-scale * sqrt(D)."""
    one = torch.ones((), device=q.device)
    return rms_norm(q, scale[:, None], eps), rms_norm(k, one, eps)


def depth_mix(sources, query, eps, norm=False):
    """Block attention residual: softmax over sources of query . RMSNorm(source); the values are the sources as they
    are, or with norm (attnres_norm) the sources at unit rms too."""
    one = torch.ones((), device=query.device)
    normed = [rms_norm(v, one, eps) for v in sources]
    logits = torch.stack([n @ query.float() for n in normed], 0)        # [S, N] fp32
    alpha = torch.softmax(logits, 0)
    h = 0
    for a, v in zip(alpha, normed if norm else sources):
        h = h + a[:, None] * v.float()
    return h, alpha


def l2_norm(x, eps):
    """x [.., D] to unit length over its last dimension."""
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def kda_conv(p, taps):
    """Causal convolution along the row, one filter per channel: y[t] = sum_j taps[:, j] * p[t - (n - 1) + j], with
    zeros before the row's first token. p [B, T, C], taps [C, n]; the last tap is the token's own."""
    n, T = taps.shape[1], p.shape[1]
    pp = F.pad(p, (0, 0, n - 1, 0))
    return sum(pp[:, j:j + T] * taps[:, j] for j in range(n))


def kda_decay(f, alog, dt, floor):
    """Log of the decay per token of every key dimension, in (floor, 0): floor * sigmoid(exp(alog[head]) * (f + dt)).
    f [.., Hd, D] fp32, alog [Hd], dt [Hd * D]. (The bounded form of Kimi's code, its "safe gate": a block of 16 tokens
    then decays by at most exp(16 * floor), which fp32 can divide by; the fast path relies on that.)"""
    return floor * torch.sigmoid(alog.exp()[:, None] * (f + dt.view(f.shape[-2:])))


def kda_scan(q, k, v, g, beta, S=None):
    """Kimi Delta Attention, a token at a time (fp32). Every head keeps a state S [D keys, D values]; at token t
        S <- exp(g_t) * S               every key dimension (row of S) decays by its own factor
        S <- S + beta_t k_t (v_t - S^T k_t)^T     the delta rule: write what v_t lacks of what S returns for k_t
        o_t = S^T q_t
    q, k, g [B, T, Hd, D] (q, k of unit length), v [B, T, Hd, D], beta [B, T, Hd]. Returns o [B, T, Hd, D] and S."""
    B, T = q.shape[:2]
    if S is None:
        S = q.new_zeros(B, q.shape[2], q.shape[3], v.shape[3])
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None]
        r = v[:, t] - (k[:, t][..., None] * S).sum(-2)
        S = S + (beta[:, t][..., None] * k[:, t])[..., None] * r[..., None, :]
        out.append((q[:, t][..., None] * S).sum(-2))
    return torch.stack(out, 1), S


def kda_inputs(cfg, proj, taps, alog, dt, act, shape, hist=None):
    """What the recurrence of a KDA layer reads, from the layer's projections of its input (proj: pq, pk, pv [N, d],
    the decay logits f [N, d] and the write logits b [N, Hd], any float dtype): q, k (unit length per head), v, the
    log decays g and the write strengths beta, as [B, T, Hd, ..] fp32; q, k, v rounded to the activation dtype.
    hist [B, taps - 1, 3d] (optional): the q, k, v projections of the tokens before these, for the convolution."""
    (B, T), d, Hd, D = shape, cfg.d_model, cfg.n_kda_head, cfg.kda_head_dim
    pq, pk, pv, f, b = proj
    qkv = torch.cat([pq, pk, pv], -1).float().view(B, T, 3 * d)
    if hist is not None:
        qkv = torch.cat([hist, qkv], 1)
        qkv = kda_conv(qkv, taps.float())[:, hist.shape[1]:]
    else:
        qkv = kda_conv(qkv, taps.float())
    q, k, v = (t.reshape(B, T, Hd, D) for t in F.silu(qkv).split(d, -1))
    q, k = l2_norm(q, cfg.norm_eps).to(act).float(), l2_norm(k, cfg.norm_eps).to(act).float()
    g = kda_decay(f.float().view(B, T, Hd, D), alog.float(), dt.float(), cfg.kda_floor)
    return q, k, v.to(act).float(), g, torch.sigmoid(b.float()).view(B, T, Hd)


def kda_output(cfg, o, gl, gb, on):
    """A KDA layer's output before W_o: every head's read o [.., Hd, D] to unit rms (gain on [D]), times the output gate
    sigmoid(gl + gb) (gl [N, d]: the gate's logits). Returns [N, d] fp32."""
    return rms_norm(o, on, cfg.norm_eps).reshape(-1, cfg.d_model) * torch.sigmoid(gl.float() + gb.float())


def route(u, router, bias, k, norm=True):
    """Sigmoid scores, biased top-k, gates normalised over the selected experts (norm=False: the plain scores).
    All fp32."""
    s = torch.sigmoid(u.float() @ router.float().t())
    idx = torch.topk(s.detach() + bias, k, dim=-1).indices
    sel = s.gather(1, idx)
    gates = sel / sel.sum(-1, keepdim=True) if norm else sel
    return idx, gates, s


def ref_forward(P, cfg, tokens, targets, bias, act=torch.bfloat16, stats=None):
    """Loss (fp32 scalar) for tokens/targets [B, T]. `P` holds the tensors to differentiate (masters or copies).

    `act` is the activation / matmul dtype. Norm statistics, depth softmax, router scores, RoPE tables and the
    loss are fp32, as in the spec's precision table.
    """
    B, T = tokens.shape
    N, d, H, Hk, D = B * T, cfg.d_model, cfg.n_head, cfg.n_kv_head, cfg.head_dim
    eps = cfg.norm_eps
    cos, sin = rope_tables(cfg, T, tokens.device)
    w = lambda name: P[name].to(act)

    b = [token_embedding(w("wte"), tokens, cfg)]
    partial = None
    maxlogit = []
    sched = cfg.schedule
    counts = [0] * cfg.n_layer
    for sub in range(2 * cfg.n_virtual):
        v, is_moe = sub // 2, sub % 2 == 1
        l = sched[v]
        gains = P[f"gains.{v}"][2:] if is_moe else P[f"gains.{v}"][:2]
        sources = b + ([partial] if partial is not None else [])
        h, _ = depth_mix(sources, gains[QUERY], eps, cfg.attnres_norm)
        u32 = rms_norm(h, gains[PRE], eps)
        u = u32.to(act)
        if not is_moe and cfg.is_kda(l):
            proj = [u @ w(f"w_{n}.{l}").t() for n in "qkv"] + [(u @ w(f"kda_f1.{l}").t()) @ w(f"kda_f2.{l}").t(), u @ w(f"kda_b.{l}").t()]
            q, kk, v, g, beta = kda_inputs(cfg, proj, P[f"kda_conv.{l}"], P[f"kda_alog.{l}"], P[f"kda_dt.{l}"], act, (B, T))
            o, _ = kda_scan(q, kk, v, g, beta)
            gl = (u @ w(f"kda_g1.{l}").t()) @ w(f"kda_g2.{l}").t()
            out = kda_output(cfg, o, gl, P[f"kda_gb.{l}"], P[f"kda_on.{l}"]).to(act) @ w(f"w_o.{l}").t()
        elif not is_moe:
            q = (u @ w(f"w_q.{l}").t()).view(B, T, H, D)
            kk = (u @ w(f"w_k.{l}").t()).view(B, T, Hk, D)
            v = (u @ w(f"w_v.{l}").t()).view(B, T, Hk, D)
            if cfg.attn_gate:   # value gate: one sigmoid per token and key/value head, from the same input as q, k, v
                gate = torch.sigmoid((u @ w(f"w_vg.{l}").t()).float())                # [N, Hk] fp32
                v = (v.float() * gate.view(B, T, Hk, 1)).to(act)
            q, kk = qk_norm(apply_rope(q, cos, sin), apply_rope(kk, cos, sin), P[f"qk_scale.{l}"], eps)
            q, kk = q.to(act), kk.to(act)
            # grouped-query attention: query head h reads the keys and values of head h // kv_ratio
            kx, vx = (t.transpose(1, 2).repeat_interleave(cfg.kv_ratio, 1) for t in (kk, v))
            qx = q.transpose(1, 2)
            if stats is not None:   # largest causal attention logit per head
                att = (qx.float() @ kx.float().transpose(-1, -2)) / math.sqrt(D)
                mask = torch.ones(T, T, dtype=torch.bool, device=att.device).tril()
                maxlogit.append(att.masked_fill(~mask, -float("inf")).amax(dim=(0, 2, 3)).detach())
            o = F.scaled_dot_product_attention(qx, kx, vx, is_causal=True)
            if cfg.attn_qgate:  # query-side value gate: one sigmoid per token and query head, on what the head read
                qg = torch.sigmoid((u @ w(f"w_qg.{l}").t()).float())                  # [N, H] fp32
                o = (o.float() * qg.view(B, T, H).transpose(1, 2)[..., None]).to(act)
            out = o.transpose(1, 2).reshape(N, d) @ w(f"w_o.{l}").t()
        else:
            idx, gates, _ = route(u, P[f"router.{l}"], bias[l], cfg.top_k, cfg.gate_norm)
            counts[l] = counts[l] + torch.bincount(idx.reshape(-1), minlength=cfg.n_expert)    # summed over the passes
            w_gu, w_d = w(f"w_gu.{l}"), w(f"w_d.{l}")
            hdim = cfg.d_expert
            out = 0
            for j in range(cfg.top_k):
                e = idx[:, j]
                hid = torch.bmm(w_gu[e], u[:, :, None])[:, :, 0]                  # [N, 2h]
                a = F.silu(hid[:, :hdim]) * hid[:, hdim:]
                a = (a.float() * gates[:, j:j + 1]).to(act)                       # gate applied before the down proj
                out = out + torch.bmm(w_d[e], a[:, :, None])[:, :, 0]
        partial = out if partial is None else partial + out
        if (sub + 1) % cfg.block_sublayers == 0:
            b.append(partial)
            partial = None
    fin = P["final"]
    h, _ = depth_mix(b, fin[QUERY], eps, cfg.attnres_norm)
    x = rms_norm(h, fin[PRE], eps).to(act)
    logits = (x @ w("lm_head").t()).float()
    loss = F.cross_entropy(logits, targets.reshape(-1))
    if stats is not None:
        stats["counts"] = torch.stack(counts)
        stats["maxlogit"] = torch.stack(maxlogit) if maxlogit else torch.zeros(0, H, device=tokens.device)   # GQA layers
        stats["logits"] = logits.detach()
    return loss
