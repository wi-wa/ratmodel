"""Exact KDA for complete 8192-position rows on Hopper.

Two forward segments, three reverse segments. Values are partitioned by
warp in the forward pass. The state gradient uses the same partition in
reverse time. Independent key slabs then use those boundary derivatives
and the restored checkpoints to compute the remaining gradients.
"""

import torch
from .cuda20 import call
from .ref_model import KDA_ADAM


def prepare(m, i, proj, f, aux, build, stream=None, norms=True):
    n = proj.shape[0]
    cfg = m.cfg
    q, k, t, v = (torch.empty_like(f) for _ in range(4))
    decay = torch.empty(n // 16, 1280, device=m.dev)
    # Only the replay consumes inverse norms. The test harness requests
    # them on the forward call as well to check both kernel variants.
    assert norms or build
    beta = torch.empty(n, 10, device=m.dev)
    rq = torch.empty_like(beta) if norms else None
    rk = torch.empty_like(beta) if norms else None
    mats = f.new_empty((n // 16 * 10, 512)) if build else None
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(
            "gates",
            "pairf",
            proj,
            f,
            aux,
            m.master["kda_conv"][i],
            m.kda_ealog[i],
            m.master["kda_dt"][i],
            q,
            k,
            t,
            v,
            decay,
            beta,
            rq,
            rk,
            mats,
            n,
            cfg.ctx,
            aux.shape[1],
            float(cfg.kda_floor),
            float(cfg.norm_eps),
        )
    return q, k, t, v, decay, beta, rq, rk, mats


def scan(q, k, t, v, decay, mats, rows, length):
    o = torch.empty_like(v)
    # Always retain full fp32 states at the boundaries. Save O and the
    # 16x16 matrices so only the input side of the recurrence is replayed.
    span = length // 32
    forward = torch.empty(rows * 10, 1, 128 * 128, device=v.device)
    call("scan", "chain", q, k, t, v, decay, mats, o, forward, rows, length, 10, span, 0)
    return o, forward


def differentiate(stream, q, k, t, v, decay, beta, mats, forward, do, rows, length, post=None):
    n = rows * 10
    dq, dk, dt, dv, u = (torch.empty_like(v) for _ in range(5))
    db, hc = torch.empty_like(beta), torch.empty_like(decay)
    span = (length // 16 + 2) // 3
    reverse = torch.empty(n, 2, 128 * 128, device=v.device)
    ck = v.new_empty((n, length // 16, 128 * 128))
    scratch = torch.empty_like(mats)

    # The outputs of these launches are disjoint. Inputs and temporary
    # storage belong to the main stream and stay live through the join.
    main = torch.cuda.current_stream()
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        call("scan", "chain", q, k, t, do, decay, mats, dv, reverse, rows, length, 10, span, 1)
    call("scan", "restore", k, t, v, decay, mats, u, ck, forward, rows, length, 10, length // 32)
    main.wait_stream(stream)
    if post is not None:
        with torch.cuda.stream(stream):
            post(True, dq, dk, dt, dv, db, hc)
    call(
        "scan",
        "grads",
        q,
        k,
        t,
        decay,
        beta,
        u,
        ck,
        do,
        dq,
        dk,
        dt,
        dv,
        db,
        hc,
        reverse,
        scratch,
        rows,
        length,
        10,
        span,
    )
    return dq, dk, dt, dv, db, hc


def filters(m, i, proj, f, rq, rk, beta, decay):
    n = proj.shape[0]
    blocks = n // 16
    dp, df, bl = torch.empty_like(proj), torch.empty_like(f), torch.empty_like(beta)
    taps = torch.empty(blocks, 3840, 4, device=m.dev)
    bias = torch.empty(blocks, 1280, device=m.dev)
    alog = torch.empty(blocks, 10, device=m.dev)
    edges = proj.new_empty((blocks * 3, 3840))

    def post(value, dq, dk, dt, dv, db, hc):
        call(
            "gates",
            "post",
            proj,
            f,
            rq,
            rk,
            beta,
            decay,
            dq,
            dk,
            dt,
            dv,
            hc,
            db,
            m.master["kda_conv"][i],
            m.kda_ealog[i],
            m.master["kda_dt"][i],
            dp,
            df,
            bl,
            taps,
            bias,
            alog,
            edges,
            n,
            m.cfg.ctx,
            float(m.cfg.kda_floor),
            int(value),
        )

    def finish():
        return dp, df, bl, lambda: (taps.sum(0), bias.sum(0), alog.sum(0))

    return post, finish


def output(m, i, o, gate, stream=None):
    n = o.shape[0]
    y = torch.empty_like(o)
    ro = torch.empty(n, 10, device=m.dev)
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(
            "gates", "out", o, gate, m.master["kda_gb"][i], m.master["kda_on"][i], y, ro, n, float(m.cfg.norm_eps)
        )
    return y, ro


def gate_backward(m, i, dy, o, gate, ro):
    n = o.shape[0]
    do, dgl = torch.empty_like(o), torch.empty_like(gate)
    gb, norm = (torch.empty(n // 16, 1280, device=m.dev) for _ in range(2))
    call("gates", "out_grad", dy, o, gate, ro, m.master["kda_gb"][i], m.master["kda_on"][i], do, dgl, gb, norm, n)
    return do, dgl, gb.sum(0), norm.sum(0).view(10, 128).sum(0)


def forward(m, l, u, B, T, out, add):
    i = m.ki[l]
    p = u @ m.work["kda_w"][i, :3840].t()
    if B == 2:
        # cuBLAS selects a different reduction for 16,384 x 288.
        # Keep the 266-column product, then align just its output.
        aux = torch.nn.functional.pad(u @ m.work["kda_w"][i, 3840:].t(), (0, 22))
    else:
        aux = u @ m.kda_pad[i].t()
    f = aux[:, :128] @ m.work["kda_f2"][i].t()
    m._toc("kda.proj_gemm")
    q, k, t, v, decay, beta, _, _, mats = prepare(m, i, p, f, aux, True, norms=False)
    m._toc("kda.inputs")
    # This projection depends only on the bottleneck and is read
    # after the scan. Allocate its output on the main stream.
    gate = torch.empty_like(f)
    main = torch.cuda.current_stream()
    m.reverse_stream.wait_stream(main)
    with torch.cuda.stream(m.reverse_stream):
        torch.mm(aux[:, 128:256], m.work["kda_g2"][i].t(), out=gate)
    o, forward = scan(q, k, t, v, decay, mats, B, T)
    main.wait_stream(m.reverse_stream)
    m._toc("kda.recurrence")
    y, _ = output(m, i, o, gate)
    m._toc("kda.output")
    m._mm(y, m.work["w_o"][l].t(), out=out, add=add)
    m._toc("kda.out_gemm")
    if m.track_gate_stats:
        m.kda_track[i, 0] = beta.mean(0)
        m.kda_track[i, 1] = (decay.log() / 16).exp().reshape(-1, 10, 128).mean((0, 2))
        m.kda_track[i, 2] = torch.sigmoid(gate.float() + m.master["kda_gb"][i]).view(-1, 10, 128).mean((0, 2))
    return dict(p=p, aux=aux, mats=mats, forward=forward, o=o)


def replay(m, l, cache):
    """Recreate the four KDA inputs and gated output during expert backward.

    Allocate all outputs on the main stream. The worker must see any
    previous uses of the recycled storage before writing to it. Both
    the original and recomputed activations stay in the layer's cache
    until the main stream joins this work at the start of backward.
    """
    i = m.ki[l]
    p, aux = cache["p"], cache["aux"]
    stream = m.reverse_stream
    f = p.new_empty((len(p), 1280))
    gate = torch.empty_like(f)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.mm(aux[:, :128], m.work["kda_f2"][i].t(), out=f)
        torch.mm(aux[:, 128:256], m.work["kda_g2"][i].t(), out=gate)
    inputs = prepare(m, i, p, f, aux, False, stream)
    y, ro = output(m, i, cache["o"], gate, stream)
    cache["replay"] = f, gate, y, ro, inputs


def auxiliary_gradient(grad, da, u):
    """Match the reduction used by the 266-column cuBLAS dW product."""
    n = u.shape[0]
    if n == 24576:
        grad.add_(da[:, 6:].contiguous().t() @ u)
        return
    assert n in (8192, 16384, 32768) and grad.shape == (266, 1280) and grad.dtype == torch.float32
    assert da.dtype == u.dtype == torch.bfloat16 and da.shape == (n, 272)
    partial = torch.bmm(da.view(8, n // 8, 272).mT, u.view(8, n // 8, 1280))
    call("gates", "merge_aux", partial, grad)


def project_backward(m, i, u, dp, df, dg, db):
    from quack import gemm_interface as Q

    n = u.shape[0]
    f = df @ m.work["kda_f2"][i]
    g = dg @ m.work["kda_g2"][i]
    # In the original 266-column dX the ten-column remainder is
    # consumed first. Preserve this with six leading zeros on both
    # operands. C is added in the epilogue before bf16 rounding.
    da = torch.cat([f.new_zeros((n, 6)), f, g, db.to(f.dtype)], dim=1)
    grad = m.acc["kda_w"][i]
    auxiliary_gradient(grad[3840:], da, u)
    dx = dp @ m.work["kda_w"][i, :3840]
    out = torch.empty_like(dx)
    Q.gemm_tuned.fn(da, m.kda_back_pad[i], out, C=dx, config=m.aux_tile)
    return out


def backward(m, l, u, g, cache, B, T):
    i = m.ki[l]
    p, aux, o = cache["p"], cache["aux"], cache["o"]
    f, gate, y, ro, inputs = cache.pop("replay")
    q, k, t, v, decay, beta, rq, rk, _ = inputs
    torch.cuda.current_stream().wait_stream(m.reverse_stream)
    m._toc("kda.replay")
    m._acc_mm(m.acc["w_o"][l], g.t(), y)
    dy = g @ m.work["w_o"][l]
    m._toc("kda.out_bwd")
    do, dgate, dgb, don = gate_backward(m, i, dy, o, gate, ro)
    m._toc("kda.output_bwd")
    post, finish = filters(m, i, p, f, rq, rk, beta, decay)
    state_grads = differentiate(
        m.reverse_stream, q, k, t, v, decay, beta, cache["mats"], cache["forward"], do, B, T, post
    )
    m._toc("kda.recurrence_bwd")
    post(False, *state_grads)
    torch.cuda.current_stream().wait_stream(m.reverse_stream)
    dp, df, db, reduce_filters = finish()
    # Start the largest weight product as soon as the convolution
    # derivatives exist. The large matrix needs no auxiliary gradients.
    m._acc_mm(m.acc["kda_w"][i, :3840], dp.t(), u)
    dtaps, ddt, dalog = reduce_filters()
    for name, grad in zip(KDA_ADAM, (dtaps, dalog, ddt, dgb, don)):
        m.acc[name][i].add_(grad)
    m._toc("kda.inputs_bwd")
    m._acc_mm(m.acc["kda_f2"][i], df.t(), aux[:, :128])
    m._acc_mm(m.acc["kda_g2"][i], dgate.t(), aux[:, 128:256])
    du = project_backward(m, i, u, dp, df, dgate, db)
    m._toc("kda.proj_bwd")
    return du
