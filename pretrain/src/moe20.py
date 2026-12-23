"""Stable top-eight routing and grouped 1280 x 320 SwiGLU experts."""

import torch
from .cuda20 import call
from . import kda20


def route_layout(idx, s_sel, ssum, counts):
    n, k = idx.shape
    assert k == 8 and idx.dtype == torch.int32
    assert counts.shape == (256,) and counts.dtype == torch.long
    assert s_sel.dtype == ssum.dtype == torch.float32 and s_sel.shape == idx.shape and ssum.numel() == n
    gates = torch.empty_like(s_sel)
    gate_rows = torch.empty_like(s_sel.view(-1))
    tok, rows = torch.empty_like(idx.view(-1)), torch.empty_like(idx)
    cu = idx.new_empty(257)
    tmp = idx.new_empty(n * 8 + (1 + (n + 127) // 128) * 256)
    call("tokens", "layout", idx, s_sel, ssum, counts, gates, gate_rows, tok, rows, cu, tmp, n)
    return dict(idx=idx, s_sel=s_sel, ssum=ssum, gates=gates, cu=cu, tok=tok, rows=rows, gate_rows=gate_rows)


def gate_backward(c, dg):
    n, k = c["idx"].shape
    assert k == 8 and c["idx"].dtype == torch.int32 and dg.dtype == torch.float32 and dg.numel() == n * k
    dL = torch.zeros(n, 256, device=dg.device, dtype=torch.bfloat16)
    call("tokens", "gate_bwd", c["idx"], c["rows"], dg, c["s_sel"], c["gates"], c["ssum"], dL, n)
    return dL


def route(m, l, u):
    # Keep all three bf16 parts of each router weight and the fp32 sum.
    n = u.shape[0]
    logits = torch.mm(u, m.router3[l], out_dtype=torch.float32)
    m._toc("moe.route.logits")
    idx = torch.empty(n, 8, dtype=torch.int32, device=u.device)
    scores = torch.empty_like(idx, dtype=torch.float32)
    den = logits.new_empty((n, 1))
    call("tokens", "top8", logits, m.bias[l], idx, scores, den, n)
    m._toc("moe.route.topk")
    layout = route_layout(idx, scores, den, m.counts[l])
    m._toc("moe.route.sort")
    return layout


def forward(m, l, u, out, add):
    from quack import gemm_interface as Q

    c = route(m, l, u)
    size = c["tok"].numel()
    h = u.new_empty((size, 640))
    a = u.new_empty((size, 320))
    tiles = c["cu"].new_empty((size // 64 + 257,))
    call("experts", "activation", u, m.work["w_gu"][l], c["tok"], c["cu"], tiles, h, a)
    m._toc("moe.gemm_gated")
    y = a.new_empty((size, 1280))
    Q.gemm_tuned.fn(a, m.work["w_d"][l].mT, y, cu_seqlens_m=c["cu"], config=m.out_tile)
    m._toc("moe.gemm_down")
    call("tokens", "combine", y, c["rows"], c["gates"], add, out, len(u))
    m._toc("moe.combine")
    c["H"], c["tiles"] = h, tiles
    return c


def pinned(x, dy, acc, first):
    # Stable ordering makes expert zero a dense product. Its gradient
    # stays fp32 all the way to the persistent accumulator.
    product = torch.mm(x.t(), dy[: len(x)], out_dtype=torch.float32)
    if first:
        acc[0].copy_(product)
    else:
        acc[0].add_(product)


def routed(x, dy, acc, c, tile, first):
    from quack import gemm_interface as Q

    n = len(x)
    Q.gemm_tuned.fn(
        x.t(),
        dy[n:],
        acc[1:],
        cu_seqlens_k=c["cu"][1:] - n,
        A_idx=c["tok"][n:],
        add_to_output=not first,
        config=tile,
    )


def combined(acc, parts, first):
    # The three sorted lists retain their per-pass token order and expert
    # boundaries. Read each fp32 accumulator once for all three products.
    x, dy, tokens, cu = zip(*parts)
    rows, n = dy[0].shape
    order = tokens[0].new_empty((255 * 10 * (n // 320),))
    call("experts", "multi", *x, *dy, *tokens, *cu, acc, order, rows, n, int(first))


def weight_gradient(m, l, name, c, x, dy):
    acc = m.acc[name][l]
    first = m.first_micro
    m.dw.submit(pinned, x, dy, acc, first and (l, name) not in m.pending)
    lo, hi = m.cfg.loop_span
    if not lo <= l < hi:
        m.dw.submit(routed, x, dy, acc, c, m.grad_tile, first)
        return
    pending = m.pending.setdefault((l, name), [])
    # A later depth-mix update writes to the residual gradient used
    # by the down matrix. Its first two contributions need snapshots.
    if name == "w_d" and len(pending) < 2:
        x = x.clone()
    pending.append((x, dy, c["tok"], c["cu"]))
    if len(pending) == 3:
        m.dw.submit(combined, acc, m.pending.pop((l, name)), first)


def backward(m, l, u, g, c):
    from quack import gemm_interface as Q

    h = c.pop("H")
    rows = h.shape[0]
    ag = h.new_empty((rows, 320))
    gate_grad = torch.empty(rows, device=g.device)
    tiles = c.pop("tiles")
    # Produce dA in bf16, then evaluate the original fp32 derivative.
    # No later operation needs H. Return dH in its storage.
    call(
        "experts",
        "activation_grad",
        g,
        m.work["w_d"][l],
        c["tok"],
        c["cu"],
        tiles,
        h,
        ag,
        c["gate_rows"],
        gate_grad,
    )
    m._toc("moe.dswiglu")
    weight_gradient(m, l, "w_d", c, g, ag)
    m.dw.fence()
    m._toc("moe.dW_d")
    weight_gradient(m, l, "w_gu", c, u, h)
    m._toc("moe.dW_gu")
    dx = h.new_empty((rows, 1280))
    Q.gemm_tuned.fn(h, m.work["w_gu"][l].mT, dx, cu_seqlens_m=c["cu"], config=m.out_tile)
    m._toc("moe.dX")
    if "kda" in c:
        kda20.replay(m, l, c.pop("kda"))
    dl = gate_backward(c, gate_grad)
    m._acc_mm(m.acc["router"][l], dl.t(), u)
    du = dl @ m.work["router"][l]
    m._toc("moe.router_bwd")
    call("tokens", "combine", dx, c["rows"], None, du, du, len(u))
    m._toc("moe.combine_bwd")
    return du
