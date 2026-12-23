"""Fused Triton kernels for the dense trunk. Inputs/outputs are bf16; all arithmetic inside is fp32.

The trunk state (block outputs, partial sums, sublayer inputs, gradient buffers) lives in one arena tensor
[n_slots, N, d], so a kernel addresses a source by its slot number.
"""
import torch
import triton
import triton.language as tl


def _p2(n):
    return triton.next_power_of_2(n)


@triton.jit
def _emb_rms(W, IDS, GRAD, OUT, D: tl.constexpr, BD: tl.constexpr, eps: tl.constexpr, backward: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BD)
    token = tl.load(IDS + row)
    x = tl.load(W + token * D + cols, mask=cols < D, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = x * inv
    if backward:
        g = tl.load(GRAD + row * D + cols, mask=cols < D, other=0).to(tl.float32)
        y = (g - y * (tl.sum(g * y, axis=0) / D)) * inv
    tl.store(OUT + row * D + cols, y, mask=cols < D)


def emb_rms(weight, ids, out, eps, grad=None):
    d = weight.shape[1]
    _emb_rms[(ids.numel(),)](weight, ids.contiguous(), grad, out, d, _p2(d), eps, grad is not None)


# ----------------------------------------------------------------------------------------------------------------
# Block attention residual + pre-norm:   h = sum_i alpha_i v_i,  alpha = softmax_i(wg . v_i * rstd_i),  u = gain*h*rstd_h
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _mix_fwd(TRUNK, SLOTS, WG, GAIN, OUT, N, d: tl.constexpr, BD: tl.constexpr, SM: tl.constexpr, S: tl.constexpr,
             RP: tl.constexpr, eps: tl.constexpr, VN: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BD)
    cmask = cols < d
    si = tl.arange(0, SM)
    smask = si < S
    slot = tl.load(SLOTS + si, mask=smask, other=0)
    wg = tl.load(WG + cols, mask=cmask, other=0.0)
    gain = tl.load(GAIN + cols, mask=cmask, other=0.0)
    m2 = smask[:, None] & cmask[None, :]
    for r in range(RP):
        row = pid * RP + r
        v = tl.load(TRUNK + (slot[:, None] * N + row) * d + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        rs = tl.rsqrt(tl.sum(v * v, axis=1) / d + eps)
        lg = tl.where(smask, tl.sum(v * wg[None, :], axis=1) * rs, float("-inf"))
        ex = tl.exp(lg - tl.max(lg, axis=0))
        alpha = ex / tl.sum(ex, axis=0)
        f = rs if VN else tl.full((SM,), 1.0, tl.float32)
        h = tl.sum((alpha * f)[:, None] * v, axis=0)
        rh = tl.rsqrt(tl.sum(h * h, axis=0) / d + eps)
        tl.store(OUT + row * d + cols, (h * rh * gain).to(OUT.dtype.element_ty), mask=cmask)


@triton.jit
def _mix_bwd(TRUNK, SLOTS, GSLOTS, DU, WG, GAIN, PG, PW, N, scale, d: tl.constexpr, BD: tl.constexpr,
             SM: tl.constexpr, S: tl.constexpr, RP: tl.constexpr, eps: tl.constexpr, STORE: tl.constexpr,
             VN: tl.constexpr):
    """Gradient of _mix_fwd. Adds (or stores) each source's gradient into its gradient slot and writes this
    program's partial sums for the gain gradient (PG) and the depth query gradient (PW)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BD)
    cmask = cols < d
    si = tl.arange(0, SM)
    smask = si < S
    slot = tl.load(SLOTS + si, mask=smask, other=0)
    gslot = tl.load(GSLOTS + si, mask=smask, other=0)
    wg = tl.load(WG + cols, mask=cmask, other=0.0)
    gain = tl.load(GAIN + cols, mask=cmask, other=0.0)
    m2 = smask[:, None] & cmask[None, :]
    pg = tl.zeros((BD,), tl.float32)
    pw = tl.zeros((BD,), tl.float32)
    for r in range(RP):
        row = pid * RP + r
        v = tl.load(TRUNK + (slot[:, None] * N + row) * d + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        rs = tl.rsqrt(tl.sum(v * v, axis=1) / d + eps)
        lg0 = tl.sum(v * wg[None, :], axis=1) * rs
        lg = tl.where(smask, lg0, float("-inf"))
        ex = tl.exp(lg - tl.max(lg, axis=0))
        alpha = ex / tl.sum(ex, axis=0)
        f = rs if VN else tl.full((SM,), 1.0, tl.float32)
        h = tl.sum((alpha * f)[:, None] * v, axis=0)
        rh = tl.rsqrt(tl.sum(h * h, axis=0) / d + eps)
        hn = h * rh
        du = tl.load(DU + row * d + cols, mask=cmask, other=0.0).to(tl.float32) * scale
        pg += du * hn
        dug = du * gain
        dh = (dug - hn * (tl.sum(dug * hn, axis=0) / d)) * rh
        da = tl.sum(v * dh[None, :], axis=1) * f
        dl = alpha * (da - tl.sum(alpha * da, axis=0))
        c = dl * rs
        e = tl.where(smask, (dl * lg0 + (alpha * da if VN else 0.0)) * rs * rs / d, 0.0)
        pw += tl.sum(c[:, None] * v, axis=0)
        dv = (alpha * f)[:, None] * dh[None, :] + c[:, None] * wg[None, :] - e[:, None] * v
        gptr = TRUNK + (gslot[:, None] * N + row) * d + cols[None, :]
        if STORE:
            tl.store(gptr, dv.to(TRUNK.dtype.element_ty), mask=m2)
        else:
            g = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
            tl.store(gptr, (g + dv).to(TRUNK.dtype.element_ty), mask=m2)
    tl.store(PG + pid * d + cols, pg, mask=cmask)
    tl.store(PW + pid * d + cols, pw, mask=cmask)


def mix_fwd(trunk, slots, n_src, wg, gain, out, eps, rp, vn=False):
    n, d = trunk.shape[1], trunk.shape[2]
    _mix_fwd[(n // rp,)](trunk, slots, wg, gain, out, n, d, _p2(d), max(2, _p2(n_src)), n_src, rp, eps, bool(vn),
                         num_warps=8)


def mix_bwd(trunk, slots, gslots, n_src, du, wg, gain, pg, pw, scale, eps, rp, store, vn=False):
    n, d = trunk.shape[1], trunk.shape[2]
    _mix_bwd[(n // rp,)](trunk, slots, gslots, du, wg, gain, pg, pw, n, scale, d, _p2(d), max(2, _p2(n_src)), n_src,
                         rp, eps, store, bool(vn), num_warps=8)


# ----------------------------------------------------------------------------------------------------------------
# Expert output combine:  out[t] = add[t] + sum_k gate[t,k] * Y[rows[t,k]]
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _combine(Y, ROWS, GATES, ADD, OUT, d: tl.constexpr, BD: tl.constexpr, K: tl.constexpr, RP: tl.constexpr,
             HAS_G: tl.constexpr, HAS_ADD: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BD)
    cmask = cols < d
    kk = tl.arange(0, K)
    for r in range(RP):
        t = pid * RP + r
        rows = tl.load(ROWS + t * K + kk).to(tl.int64)
        y = tl.load(Y + rows[:, None] * d + cols[None, :], mask=(rows[:, None] >= 0) & cmask[None, :], other=0.0).to(tl.float32)
        if HAS_G:
            g = tl.load(GATES + t * K + kk)
            acc = tl.sum(y * g[:, None], axis=0)
        else:
            acc = tl.sum(y, axis=0)
        if HAS_ADD:
            acc += tl.load(ADD + t * d + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(OUT + t * d + cols, acc.to(OUT.dtype.element_ty), mask=cmask)


def combine(y, rows, gates, add, out, rp=4):
    n, k = rows.shape
    d = y.shape[1]
    _combine[(n // rp,)](y, rows, gates if gates is not None else y, add if add is not None else y, out, d, _p2(d), k,
                         rp, gates is not None, add is not None, num_warps=4)


# ----------------------------------------------------------------------------------------------------------------
# RoPE + QK-norm on the query/key parts of the fused qkv projection, and the gradient of both.
#   q' = TQ[head] * rot(q) * rq,  k' = rot(k) * rk,  r = rsqrt(mean over the head's D values of x^2 + eps)
# The attention then computes q' . k' / sqrt(D) = TQ * sqrt(D) * cos(q, k).
# Grouped-query attention: q has H heads (d = H * D wide), k and v have HK heads (dk = HK * D wide); a row of the
# projection is [q | k | v], d + 2 dk wide.
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _rope_fwd(X, COS, SIN, TQ, Q, KO, VO, RQ, RK, G, T, d: tl.constexpr, dk: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
              HP: tl.constexpr, HK: tl.constexpr, HKP: tl.constexpr, DKP: tl.constexpr, half: tl.constexpr, eps: tl.constexpr,
              HAS_G: tl.constexpr):
    # rotate and normalise q and k, copy (or gate) v, store the rstd of every q head and every k head
    row = tl.program_id(0)
    W = d + 2 * dk
    f = tl.arange(0, half)
    pos = row % T
    cos = tl.expand_dims(tl.load(COS + pos * half + f), 0)
    sin = tl.expand_dims(tl.load(SIN + pos * half + f), 0)
    hh = tl.arange(0, HP)
    hm = hh < H
    m = hm[:, None] & (f[None, :] < half)
    o = hh[:, None] * D + f[None, :]
    tq = tl.load(TQ + hh, mask=hm, other=0.0)
    a = tl.load(X + row * W + o, mask=m, other=0.0).to(tl.float32)
    b = tl.load(X + row * W + o + half, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(a * a + b * b, axis=1) / D + eps)
    sc = tl.expand_dims(r * tq, 1)
    tl.store(Q + row * d + o, ((a * cos - b * sin) * sc).to(Q.dtype.element_ty), mask=m)
    tl.store(Q + row * d + o + half, ((a * sin + b * cos) * sc).to(Q.dtype.element_ty), mask=m)
    tl.store(RQ + row * H + hh, r, mask=hm)
    hk = tl.arange(0, HKP)
    km = hk < HK
    m = km[:, None] & (f[None, :] < half)
    o = hk[:, None] * D + f[None, :]
    a = tl.load(X + row * W + d + o, mask=m, other=0.0).to(tl.float32)
    b = tl.load(X + row * W + d + o + half, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(a * a + b * b, axis=1) / D + eps)
    sc = tl.expand_dims(r, 1)
    tl.store(KO + row * dk + o, ((a * cos - b * sin) * sc).to(KO.dtype.element_ty), mask=m)
    tl.store(KO + row * dk + o + half, ((a * sin + b * cos) * sc).to(KO.dtype.element_ty), mask=m)
    tl.store(RK + row * HK + hk, r, mask=km)
    if HAS_G:                 # value gate: v of key/value head h times G[row, h]
        dd = tl.arange(0, D)
        mv = km[:, None] & (dd[None, :] < D)
        ov = hk[:, None] * D + dd[None, :]
        gate = tl.load(G + row * HK + hk, mask=km, other=0.0)
        vv = tl.load(X + row * W + d + dk + ov, mask=mv, other=0.0).to(tl.float32)
        tl.store(VO + row * dk + ov, (vv * gate[:, None]).to(VO.dtype.element_ty), mask=mv)
    else:
        cv = tl.arange(0, DKP)
        tl.store(VO + row * dk + cv, tl.load(X + row * W + d + dk + cv, mask=cv < dk), mask=cv < dk)


@triton.jit
def _rope_bwd(DQ, DK, DV, Q, KI, RQ, RK, TQ, COS, SIN, DX, SQ, G, VI, SG, T, d: tl.constexpr, dk: tl.constexpr, D: tl.constexpr,
              H: tl.constexpr, HP: tl.constexpr, HK: tl.constexpr, HKP: tl.constexpr, DKP: tl.constexpr, half: tl.constexpr,
              HAS_G: tl.constexpr):
    """DQ, DK: gradients of the attention inputs q', k' (Q, KI). Writes the gradient of the qkv projection into DX
    and SQ[row, head] = <DQ, Q>, whose sum over rows divided by TQ is the gradient of TQ.
    With the value gate (v' = gate * v, VI = v'): the v part of DX is gate * DV, and SG[row, key/value head] is the
    gradient of the gate's logit, <DV, v> * gate * (1 - gate) = <DV, v'> * (1 - gate)."""
    row = tl.program_id(0)
    W = d + 2 * dk
    f = tl.arange(0, half)
    pos = row % T
    cos = tl.expand_dims(tl.load(COS + pos * half + f), 0)
    sin = tl.expand_dims(tl.load(SIN + pos * half + f), 0)
    hh = tl.arange(0, HP)
    hm = hh < H
    m = hm[:, None] & (f[None, :] < half)
    o = hh[:, None] * D + f[None, :]
    tq = tl.load(TQ + hh, mask=hm, other=1.0)
    tq = tl.where(tl.abs(tq) < 1e-6, 1e-6, tq)
    # q' = tq * qn, qn = rot(q) * r:  d rot(q) = r * (tq * dq' - qn * <tq * dq', qn> / D) = r * tq * dq' - q' * r * <dq', q'> / (D * tq)
    a = tl.load(DQ + row * d + o, mask=m, other=0.0).to(tl.float32)
    b = tl.load(DQ + row * d + o + half, mask=m, other=0.0).to(tl.float32)
    xa = tl.load(Q + row * d + o, mask=m, other=0.0).to(tl.float32)
    xb = tl.load(Q + row * d + o + half, mask=m, other=0.0).to(tl.float32)
    r = tl.load(RQ + row * H + hh, mask=hm, other=0.0)
    s = tl.sum(a * xa + b * xb, axis=1)
    tl.store(SQ + row * H + hh, s, mask=hm)
    c1 = tl.expand_dims(r * tq, 1)
    c2 = tl.expand_dims(r * s / (D * tq), 1)
    a = a * c1 - xa * c2
    b = b * c1 - xb * c2
    tl.store(DX + row * W + o, (a * cos + b * sin).to(DX.dtype.element_ty), mask=m)
    tl.store(DX + row * W + o + half, (b * cos - a * sin).to(DX.dtype.element_ty), mask=m)
    # k' = rot(k) * r:  d rot(k) = r * (dk' - k' * <dk', k'> / D)
    hk = tl.arange(0, HKP)
    km = hk < HK
    m = km[:, None] & (f[None, :] < half)
    o = hk[:, None] * D + f[None, :]
    a = tl.load(DK + row * dk + o, mask=m, other=0.0).to(tl.float32)
    b = tl.load(DK + row * dk + o + half, mask=m, other=0.0).to(tl.float32)
    xa = tl.load(KI + row * dk + o, mask=m, other=0.0).to(tl.float32)
    xb = tl.load(KI + row * dk + o + half, mask=m, other=0.0).to(tl.float32)
    r = tl.load(RK + row * HK + hk, mask=km, other=0.0)
    s = tl.sum(a * xa + b * xb, axis=1)
    c1 = tl.expand_dims(r, 1)
    c2 = tl.expand_dims(r * s / D, 1)
    a = a * c1 - xa * c2
    b = b * c1 - xb * c2
    tl.store(DX + row * W + d + o, (a * cos + b * sin).to(DX.dtype.element_ty), mask=m)
    tl.store(DX + row * W + d + o + half, (b * cos - a * sin).to(DX.dtype.element_ty), mask=m)
    if HAS_G:
        dd = tl.arange(0, D)
        mv = km[:, None] & (dd[None, :] < D)
        ov = hk[:, None] * D + dd[None, :]
        gate = tl.load(G + row * HK + hk, mask=km, other=0.0)
        dv = tl.load(DV + row * dk + ov, mask=mv, other=0.0).to(tl.float32)
        vv = tl.load(VI + row * dk + ov, mask=mv, other=0.0).to(tl.float32)
        tl.store(SG + row * HK + hk, tl.sum(dv * vv, axis=1) * (1.0 - gate), mask=km)
        tl.store(DX + row * W + d + dk + ov, (dv * gate[:, None]).to(DX.dtype.element_ty), mask=mv)
    else:
        cv = tl.arange(0, DKP)
        tl.store(DX + row * W + d + dk + cv, tl.load(DV + row * dk + cv, mask=cv < dk), mask=cv < dk)


def rope_fwd(x, cos, sin, tq, q, k, v, rq, rk, T, cfg, gate=None):
    """x [N, d + 2 dk] -> q [B, T, H, D], k, v [B, T, HK, D] (q, k rotated and QK-normed; q scaled by tq [H]);
    rq [N, H], rk [N, HK]: fp32 rstd. gate [N, HK] fp32 (optional): the value gate, v of key/value head h is
    multiplied by it."""
    _rope_fwd[(x.shape[0],)](x, cos, sin, tq, q, k, v, rq, rk, gate if gate is not None else rq, T, cfg.d_model, cfg.kv_dim,
                             cfg.head_dim, cfg.n_head, max(2, _p2(cfg.n_head)), cfg.n_kv_head, max(2, _p2(cfg.n_kv_head)),
                             _p2(cfg.kv_dim), cfg.head_dim // 2, cfg.norm_eps, gate is not None, num_warps=4)


def rope_bwd(dq, dk, dv, q, k, rq, rk, tq, cos, sin, dx, sq, T, cfg, gate=None, v=None, sg=None):
    """gate, v (the gated values the attention read) and sg [N, HK] (out: gradient of the gate logits): the value gate."""
    has = gate is not None
    _rope_bwd[(dx.shape[0],)](dq, dk, dv, q, k, rq, rk, tq, cos, sin, dx, sq, gate if has else rq, v if has else q,
                              sg if has else sq, T, cfg.d_model, cfg.kv_dim, cfg.head_dim, cfg.n_head,
                              max(2, _p2(cfg.n_head)), cfg.n_kv_head, max(2, _p2(cfg.n_kv_head)), _p2(cfg.kv_dim),
                              cfg.head_dim // 2, has, num_warps=4)


# ----------------------------------------------------------------------------------------------------------------
# Cross-entropy on bf16 logits, fp32 arithmetic. Overwrites the logits with (softmax - onehot).
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _ce(X, TGT, LOSS, V: tl.constexpr, BV: tl.constexpr, nchunk: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BV)
    base = X + row.to(tl.int64) * V
    mx = float("-inf")
    for c in tl.static_range(nchunk):
        x = tl.load(base + c * BV + cols).to(tl.float32)
        mx = tl.maximum(mx, tl.max(x, axis=0))
    se = 0.0
    for c in tl.static_range(nchunk):
        x = tl.load(base + c * BV + cols).to(tl.float32)
        se += tl.sum(tl.exp(x - mx), axis=0)
    tgt = tl.load(TGT + row)
    xt = tl.load(base + tgt).to(tl.float32)
    tl.store(LOSS + row, mx + tl.log(se) - xt)
    inv = 1.0 / se
    for c in tl.static_range(nchunk):
        x = tl.load(base + c * BV + cols).to(tl.float32)
        p = tl.exp(x - mx) * inv
        p = tl.where(cols + c * BV == tgt, p - 1.0, p)
        tl.store(base + c * BV + cols, p.to(X.dtype.element_ty))


def cross_entropy_(logits, targets, loss):
    """In place: logits <- softmax(logits) - onehot(targets); loss[row] <- -log p[target] (fp32)."""
    n, v = logits.shape
    bv = min(v, 4096)
    assert v % bv == 0
    _ce[(n,)](logits, targets, loss, v, bv, v // bv, num_warps=8)


# ----------------------------------------------------------------------------------------------------------------
# Muon for the expert tensors. Stored layout W [E, d, NP*h] (NP = 2: gate/up interleaved on the last dim).
# Newton-Schulz works on the de-interleaved tall matrices U [E, NP, d, h].
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _muon_prep(G, M, ACT, U, SS, mu, d: tl.constexpr, W: tl.constexpr, BW: tl.constexpr, NP: tl.constexpr,
               h: tl.constexpr, BR: tl.constexpr, NB: tl.constexpr, CLEAR: tl.constexpr):
    """M <- mu M + G (kept if the expert is idle); U <- mu M + G (Nesterov), de-interleaved, bf16;
    Clear G only if requested. SS[e, parity, block] <- partial sum of squares of the bf16 U (fp32)."""
    e = tl.program_id(0)
    blk = tl.program_id(1)
    cols = tl.arange(0, BW)
    cmask = cols < W
    act = tl.load(ACT + e)
    par = cols % NP
    j = cols // NP
    ss0 = 0.0
    ss1 = 0.0
    for r in tl.static_range(BR):
        c = blk * BR + r
        off = (e.to(tl.int64) * d + c) * W + cols
        g = tl.load(G + off, mask=cmask, other=0.0)
        m = tl.load(M + off, mask=cmask, other=0.0).to(tl.float32)
        mn = mu * m + g
        u = (mu * mn + g).to(tl.bfloat16)
        tl.store(M + off, tl.where(act > 0, mn, m).to(tl.bfloat16), mask=cmask)
        if CLEAR:
            tl.store(G + off, tl.zeros_like(g), mask=cmask)
        tl.store(U + ((e.to(tl.int64) * NP + par) * d + c) * h + j, u, mask=cmask)
        uf = u.to(tl.float32)
        sq = tl.where(cmask, uf * uf, 0.0)
        ss0 += tl.sum(tl.where(par == 0, sq, 0.0), axis=0)
        ss1 += tl.sum(tl.where(par == 1, sq, 0.0), axis=0)
    tl.store(SS + (e * NP + 0) * NB + blk, ss0)
    if NP == 2:
        tl.store(SS + (e * NP + 1) * NB + blk, ss1)


@triton.jit
def _scale_gram(X, SCALE, A: tl.constexpr, W: tl.constexpr):
    block, m = tl.program_id(0), tl.program_id(1)
    pos = block * W + tl.arange(0, W)
    i = m * 320 * 320 + pos
    x = tl.load(X + i)
    if A != 0.0:
        # First round the diagonal addition as P.diagonal().add_ does.
        x = tl.where(pos % 321 == 0, (x.to(tl.float32) + A).to(tl.bfloat16), x)
    scale = tl.load(SCALE + m)
    tl.store(X + i, (x.to(tl.float32) * scale).to(tl.bfloat16))


def scale_gram_(x, scale, diagonal=0.0):
    """Scale a batch of 320x320 bf16 matrices, without an fp32 temporary."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[1:] == (320, 320)
    assert scale.is_contiguous() and scale.dtype == torch.float32 and scale.numel() == len(x)
    _scale_gram[(50, len(x))](x, scale, diagonal, 2048)


@triton.jit
def _muon_apply(O, WM, WB, ACT, decay, step, d: tl.constexpr, W: tl.constexpr, BW: tl.constexpr, NP: tl.constexpr,
                h: tl.constexpr, BR: tl.constexpr):
    """W <- decay * W - step * O for active experts; also writes the bf16 working copy."""
    e = tl.program_id(0)
    blk = tl.program_id(1)
    cols = tl.arange(0, BW)
    cmask = cols < W
    act = tl.load(ACT + e)
    par = cols % NP
    j = cols // NP
    for r in range(BR):
        c = blk * BR + r
        off = (e.to(tl.int64) * d + c) * W + cols
        w = tl.load(WM + off, mask=cmask, other=0.0)
        o = tl.load(O + ((e.to(tl.int64) * NP + par) * d + c) * h + j, mask=cmask, other=0.0).to(tl.float32)
        wn = tl.where(act > 0, decay * w - step * o, w)
        tl.store(WM + off, wn, mask=cmask)
        tl.store(WB + off, wn.to(tl.bfloat16), mask=cmask)


def muon_prep(G, M, active, U, mu, n_par, br=8, clear=True):
    """G fp32 / M bf16 [E, d, n_par*h]; U bf16 [E*n_par, d, h]. Returns the fp32 sum of squares per matrix."""
    E, d, W = G.shape
    nb = d // br
    ss = torch.empty(E * n_par, nb, device=G.device)
    _muon_prep[(E, nb)](G, M, active, U, ss, mu, d, W, _p2(W), n_par, W // n_par, br, nb, clear, num_warps=4)
    return ss.sum(1)


def muon_apply(O, WM, WB, active, decay, step, n_par, br=8):
    E, d, W = WM.shape
    _muon_apply[(E, d // br)](O, WM, WB, active, decay, step, d, W, _p2(W), n_par, W // n_par, br, num_warps=4)


# ----------------------------------------------------------------------------------------------------------------
# SwiGLU backward for the expert rows (alternative to quack's fused dgated epilogue).
#   H [R, 2h] interleaved (gate even, up odd), DA [R, h] = d(ungated post-activation), GATE [R] fp32
#   DH = gate_r * dSwiGLU,  AG = gate_r * silu(g) * u,  DG[r] = <silu(g) * u, DA>
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _dswiglu(H, DA, GATE, DH, AG, DG, h: tl.constexpr, BH: tl.constexpr, RP: tl.constexpr):
    pid = tl.program_id(0)
    j = tl.arange(0, BH)
    jm = j < h
    for r in range(RP):
        row = (pid * RP + r).to(tl.int64)
        g = tl.load(H + row * (2 * h) + 2 * j, mask=jm, other=0.0).to(tl.float32)
        u = tl.load(H + row * (2 * h) + 2 * j + 1, mask=jm, other=0.0).to(tl.float32)
        da = tl.load(DA + row * h + j, mask=jm, other=0.0).to(tl.float32)
        gate = tl.load(GATE + row)
        sg = tl.sigmoid(g)
        silu = g * sg
        post = silu * u
        tl.store(DG + row, tl.sum(post * da, axis=0))
        dag = da * gate
        tl.store(DH + row * (2 * h) + 2 * j, (dag * u * (sg + silu * (1.0 - sg))).to(DH.dtype.element_ty), mask=jm)
        tl.store(DH + row * (2 * h) + 2 * j + 1, (dag * silu).to(DH.dtype.element_ty), mask=jm)
        tl.store(AG + row * h + j, (post * gate).to(AG.dtype.element_ty), mask=jm)


def dswiglu(H, dA, gate_rows, dH, Ag, dgate, rp=8):
    R, h = dA.shape
    _dswiglu[(R // rp,)](H, dA, gate_rows, dH, Ag, dgate, h, _p2(h), rp, num_warps=4)


# ----------------------------------------------------------------------------------------------------------------
# Routing: fp32 sigmoid scores, selection bias, exact top-k (k successive arg-maxes), unbiased selected scores.
# ----------------------------------------------------------------------------------------------------------------
@triton.jit
def _route(LOGIT, BIAS, IDX, SSEL, SSUM, E: tl.constexpr, BE: tl.constexpr, K: tl.constexpr, RP: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BE)
    cm = cols < E
    bias = tl.load(BIAS + cols, mask=cm, other=0.0)
    for r in range(RP):
        row = pid * RP + r
        s = tl.sigmoid(tl.load(LOGIT + row * E + cols, mask=cm, other=0.0))
        sel = tl.where(cm, s + bias, float("-inf"))
        tot = 0.0
        for k in tl.static_range(K):
            i = tl.argmax(sel, axis=0)
            sv = tl.sum(tl.where(cols == i, s, 0.0), axis=0)
            tl.store(IDX + row * K + k, i)
            tl.store(SSEL + row * K + k, sv)
            tot += sv
            sel = tl.where(cols == i, float("-inf"), sel)
        tl.store(SSUM + row, tot)


def route(logits, bias, k, rp=16):
    """logits fp32 [N, E] -> idx int32 [N, k] (descending biased score), s_sel fp32 [N, k], ssum fp32 [N, 1]."""
    n, e = logits.shape
    idx = torch.empty(n, k, dtype=torch.int32, device=logits.device)
    s_sel = torch.empty(n, k, device=logits.device)
    ssum = torch.empty(n, 1, device=logits.device)
    _route[(n // rp,)](logits, bias, idx, s_sel, ssum, e, _p2(e), k, rp, num_warps=2)
    return idx, s_sel, ssum
