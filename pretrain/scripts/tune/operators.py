"""Operator checks specific to the optional 20-layer path. One Hopper.

Run before the full-model paired check. In particular, use nonuniform write
strengths, near-unit decay, ties and empty experts. All masks keep whole rows.
"""

from types import SimpleNamespace

import torch

from src import cuda_ext as ref, kda20, moe20, mtp20
from src.cuda20 import call
from src.ref_model import PIN_BIAS

bf = torch.bfloat16


def random(*shape, dtype=torch.float32):
    return torch.randn(*shape, device="cuda", dtype=dtype)


def same(what, actual, expected):
    assert len(actual) == len(expected)
    for i, (x, y) in enumerate(zip(actual, expected)):
        if not (x.dtype == y.dtype and torch.equal(x, y) and torch.isfinite(x).all()):
            raise AssertionError(
                (
                    what,
                    i,
                    x.shape,
                    y.shape,
                    x.dtype,
                    y.dtype,
                    int((x != y).sum()),
                    float((x.float() - y.float()).abs().max()),
                )
            )


def routing(n, case):
    x = random(n, 768)
    x[:, 256:512] *= 0.001
    x[:, 512:] *= 1e-5
    bias = random(256) * 0.01
    if case == "tie":
        x.zero_()
        bias.zero_()
    elif case == "saturated":
        x.mul_(128)
        bias[1:] = -0.5
    bias[0] = PIN_BIAS
    expected = ref.route(x, bias, 8)
    ix, s, total = [torch.empty_like(y) for y in expected]
    call("tokens", "top8", x, bias, ix, s, total, n)
    same("top8", (ix, s, total), expected)
    assert (ix[:, 0] == 0).all()
    counts = torch.arange(256, device="cuda")
    old = counts.clone()
    c = moe20.route_layout(ix, s, total, counts)
    flat = ix.flatten()
    lengths = torch.bincount(flat, minlength=256)
    perm = flat.argsort(stable=True)
    rows = perm.argsort().int().view_as(ix)
    cu = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).int()
    gates = s / total
    same(
        "layout",
        (counts - old, c["tok"], c["cu"], c["gates"], c["gate_rows"], c["rows"]),
        (lengths, (perm // 8).int(), cu, gates, gates.flatten()[perm], rows),
    )
    dy = random(n * 8)
    dg = dy[rows.long()]
    ds = (dg - (dg * gates).sum(-1, keepdim=True)) / total
    dl = ds * s * (1 - s)
    want = torch.zeros(n, 256, device="cuda", dtype=bf).scatter_(1, ix.long(), dl.to(bf))
    same("gate gradient", (moe20.gate_backward(c, dy),), (want,))
    print("routing and stable layout passed", case, n)


def sequence(b):
    t = 8192
    n = b * t
    c = SimpleNamespace(ctx=t, norm_eps=3e-7, kda_floor=-5.0)
    taps = 0.1 * random(3840, 4)
    taps[:, -1] += 1
    ea = random(10).mul_(0.1).exp_()
    dt = random(1280) - 3
    dt[::16] = -32
    dt[1::16] = 1
    gb = random(1280)
    on = 1 + 0.1 * random(128)
    m = SimpleNamespace(
        cfg=c,
        master={
            k: v.unsqueeze(0) for k, v in [("kda_conv", taps), ("kda_dt", dt), ("kda_gb", gb), ("kda_on", on)]
        },
        kda_ealog=[ea],
        dev="cuda",
    )
    p = random(n, 3840, dtype=bf)
    f = random(n, 1280, dtype=bf)
    aux = random(n, 288, dtype=bf)
    aux[::7, 256:266] = -32
    aux[1::7, 256:266] = 32
    # The padding to the right must never contribute.
    aux[:, 266:] = float("nan")
    base = ref.kda_prep(p, f, aux, 256, taps, ea, dt, t, 128, c.kda_floor, c.norm_eps)
    make = kda20.prepare(m, 0, p, f, aux, True)
    same("KDA inputs", make[:8], base)
    forward_only = kda20.prepare(m, 0, p, f, aux, True, norms=False)
    assert forward_only[6:8] == (None, None)
    same("KDA forward inputs without norms", forward_only[:6], base[:6])
    same("KDA forward matrices without norms", forward_only[8:], make[8:])
    replay = kda20.prepare(m, 0, p, f, aux, False)
    same("KDA replay inputs", replay[:8], base)
    q, k, kt, v, decay, beta, rq, rk, mats = make
    o, u, ck = ref.kda_fwd(*base[:6], t, 128)
    read, forward = kda20.scan(q, k, kt, v, decay, mats, b, t)
    same("state outputs", (read,), (o,))
    gate = random(n, 1280, dtype=bf)
    y, ro = ref.kda_out(o, gate, gb, on, 128, c.norm_eps)
    same("output gate", kda20.output(m, 0, read, gate), (y, ro))
    dy = random(n, 1280, dtype=bf)
    want = ref.kda_out_bwd(dy, o, gate, ro, gb, on, 128)
    gate_grad = kda20.gate_backward(m, 0, dy, read, gate, ro)
    same("output derivatives", gate_grad, want)
    do = want[0]
    expected = ref.kda_bwd(q, k, kt, decay, beta, u, ck, do, t, 128)
    post, finish = kda20.filters(m, 0, p, f, rq, rk, beta, decay)
    worker = torch.cuda.Stream()
    actual = kda20.differentiate(worker, q, k, kt, v, decay, beta, mats, forward, do, b, t, post)
    post(False, *actual)
    torch.cuda.current_stream().wait_stream(worker)
    same("all state derivatives", actual, expected)
    dq, dk, dkt, dv, db, hc = expected
    inputs = (p, f, rq, rk, beta, decay, dq, dk, dkt, dv)
    gradients = ref.kda_prep_bwd(*inputs, hc, db, taps, ea, dt, t, 128, c.kda_floor)
    dp, df, db, finish_rest = finish()
    same("all filter derivatives", (dp, df, db, *finish_rest()), gradients)
    print("KDA forward, restore and backward passed", b, t)


def check_depth():
    """All source counts, boundaries, eight updates per deferred gradient."""
    from src.fast_model import FastModel
    from src.fast20 import Fast20Model

    n = 512
    c = SimpleNamespace(n_blocks=10, block_sublayers=8, n_virtual=40, attnres_norm=False, norm_eps=3e-7)
    base, fast = FastModel.__new__(FastModel), Fast20Model.__new__(Fast20Model)
    weights = random(81, 1280) * 0.025
    gains = random(81, 1280) * 0.1 + 1.0
    for model in (base, fast):
        model.cfg = c
        model.dev = "cuda"
        model.kern = "cuda"
        model.profile = False
        model._toc = lambda *args: None
        model._build_slots()
        model.wg_tab, model.gain_tab = weights, gains
        model.dw = SimpleNamespace(wait_for_read=lambda: None, join=lambda: None)
        model.sv_alpha, model.sv_rs, model.sv_lg = (random(81, n, 20) for _ in range(3))
        model.sv_rh = random(81, n)
        model.pgw = random(2, n // 16, 1280)
        model.dgw = random(81, 2, 1280)
    base.trunk = random(base.n_slots, n, 1280, dtype=bf)
    fast.trunk = base.trunk.clone()

    def front(m, i):
        y = m.trunk[m.slot_u[i]]
        m._mix_fwd(i, y)
        s = m.n_src[i]
        return (y, m.sv_alpha[i, :, :s], m.sv_rs[i, :, :s], m.sv_lg[i, :, :s], m.sv_rh[i])

    for i in range(81):
        same(f"depth read {i}", front(fast, i), front(base, i))
    for i in range(80, -1, -1):
        dy = random(n, 1280, dtype=bf)
        for m in (base, fast):
            m._mix_bwd(i, dy, 0.25 if i == 80 else 1.0, i == 80)
        same(f"depth gain/query {i}", (fast.dgw[i],), (base.dgw[i],))
        if i % 8 == 0:
            first = base.slot_g[0]
            same(f"depth residual {i}", (fast.trunk[first:],), (base.trunk[first:],))
    print("all 81 depth reads and deferred updates passed")


def check_tokens():
    n = 1024
    ids = torch.randint(32768, (n,), device="cuda")
    ids[:2] = torch.tensor([0, 32767], device="cuda")
    for peak in (False, True):
        logits = random(n, 32768, dtype=bf)
        if peak:
            top = logits.amax(-1).float() + torch.rand(n, device="cuda") * 25
            logits[torch.arange(n, device="cuda"), ids] = top.bfloat16()
        want = logits.clone()
        base = torch.empty(n, device="cuda")
        loss = torch.empty_like(base)
        ref.cross_entropy_(want, ids, base)
        mtp20.main_ce(logits, ids, loss)
        same("main loss and derivative", (loss, logits), (base, want))

    for n in (8192, 16384, 24576, 32768):
        ids = torch.randint(32768, (n,), device="cuda")
        ids[:4095] = 0
        ids[::4] = 0
        ids[-32:] = 32767
        d = random(n, 1280, dtype=bf)
        d *= torch.exp2(torch.randint(-18, 8, (n, 1), device="cuda").float())
        d[::167].zero_()
        expected = None
        for dd, t in zip(d.split(4096), ids.split(4096)):
            part = torch.ops.aten.embedding_dense_backward(dd, t, 32768, -1, False)
            expected = part if expected is None else expected.add_(part)
        same("MTP embedding", (mtp20.embedding_grad(ids, d),), (expected,))
    print("main CE and grouped MTP embedding passed")


@torch.enable_grad()
def check_mtp_ce():
    # Compare the per-token NLL, the reporting reduction and the scaled
    # logits gradient separately. The trainer uses reduction="sum".
    weight = 0.3
    torch.manual_seed(7424)
    n = 4096
    ids = torch.randint(32768, (n,), device="cuda")
    ids[:2] = torch.tensor([0, 32767], device="cuda")
    for case in ("plain", "peaks", "masked", "empty"):
        x = random(n, 32768, dtype=bf)
        if case == "peaks":
            top = x.amax(-1).float() + torch.rand(n, device="cuda") * 25
            x[torch.arange(n, device="cuda"), ids] = top.bfloat16()
        if case == "masked":
            ids[::13] = -100
        if case == "empty":
            ids.fill_(-100)
        out = x.clone()
        loss = torch.empty(n, device="cuda")
        call("tokens", "mtp_ce", out, ids, loss, float(weight), n)
        logits = x.requires_grad_()
        cross_entropy = torch.nn.functional.cross_entropy
        base = cross_entropy(logits.float(), ids, ignore_index=-100, reduction="sum")
        (base * weight).backward()
        per_token = cross_entropy(x.detach().float(), ids, ignore_index=-100, reduction="none")
        print(
            "MTP CE",
            case,
            "per-token, gradient mismatches",
            int((loss != per_token).sum()),
            int((out != logits.grad).sum()),
            "max differences",
            float((loss - per_token).abs().max()),
            float((out.float() - logits.grad.float()).abs().max()),
            "report sums",
            float(base.detach()),
            float(per_token.sum()),
            float(loss.sum()),
        )
        same("MTP loss and derivative", (loss, out), (per_token, logits.grad))
        assert abs(float(loss.sum() - base.detach())) / n < 1e-4
    print("MTP CE passed")


def idle_experts():
    # Send every token to the same eight experts, including expert zero.
    # Poison the routed gradient storage. A missed write will leave a NaN.
    from quack.gemm_config import GemmConfig

    tile = GemmConfig(
        tile_m=256,
        tile_n=160,
        pingpong=False,
        cluster_m=1,
        cluster_n=1,
        max_swizzle_size=8,
        is_dynamic_persistent=True,
    )
    n = 1024
    bounds = torch.arange(257, device="cuda", dtype=torch.int32).clamp_max_(8) * n
    tok = torch.arange(n, device="cuda", dtype=torch.int32).repeat(8)
    c = {"cu": bounds, "tok": tok}
    x = random(n, 1280, dtype=bf)
    for width in (320, 640):
        dy = random(8 * n, width, dtype=bf)
        out = torch.empty((256, 1280, width), device="cuda")
        saved = []
        for multi in (False, True):

            def apply(first):
                moe20.pinned(x, dy, out, first)
                if multi:
                    moe20.combined(out, [(x, dy, tok, bounds)] * 3, first)
                else:
                    moe20.routed(x, dy, out, c, tile, first)

            out.fill_(float("nan"))
            apply(True)
            assert not out[8:].count_nonzero()
            y = out[:8].clone()
            assert torch.isfinite(y).all() and (y.norm(dim=(1, 2)) > 0).all()
            apply(False)
            assert torch.equal(out[:8], 2 * y)
            assert not out[8:].count_nonzero()
            saved.append(y)
        one, three = saved
        assert torch.equal(one[0], three[0])
        diff = (one[1:] * 3 - three[1:]).norm() / three[1:].norm()
        assert diff < 1e-4, float(diff)
    print("first gradient and idle experts passed")


def check_replica():
    from src.fast20 import checksum

    # Cover incomplete vectors and both scalar and vectorized tails.
    for n in (1, 25, 4096, 4097, 4501, (1 << 24) + 13):
        for dtype in (torch.float32, bf):
            x = torch.randint(-100, 100, (n,), dtype=dtype, device="cuda")
            a = checksum(x)
            want = torch.stack((x.double().sum(), x.double().abs().sum()))
            assert torch.equal(a, want)
            x[-1] += 1
            b = checksum(x)
            assert not torch.equal(a, b)
            x[-1] = float("nan")
            assert torch.isnan(checksum(x)).all()
    print("replica checksums passed")


def check_auxiliary():
    # Exercise rounding at the last sum by assigning one nonzero
    # term to each K slice. Use signs and a wide range of exponents.
    for b in (1, 2, 3, 4):
        n = b * 8192
        rows = torch.arange(8, device="cuda") * (n // 8)
        for i in range(8):
            a = torch.zeros(n, 266, device="cuda", dtype=bf)
            u = torch.zeros(n, 1280, device="cuda", dtype=bf)
            if i < 6:
                a[rows] = torch.sign(torch.randn(8, 266, device="cuda", dtype=bf))
                exponents = torch.randint(-22, 4, (8, 1280), device="cuda")
                u[rows] = (torch.randn(8, 1280, device="cuda") * 2.0**exponents).to(bf)
            else:
                a.normal_().mul_(1e-6)
                u.normal_()
            init = torch.zeros(266, 1280, device="cuda")
            if i % 2:
                init.normal_(std=1e-7)
            expect = init.clone().add_(a.t() @ u)
            kda20.auxiliary_gradient(init, torch.nn.functional.pad(a, (6, 0)), u)
            assert torch.equal(init, expect), (b, i, int((init != expect).sum()))
    print("ordered auxiliary products passed")


if __name__ == "__main__":
    torch.manual_seed(651)
    with torch.no_grad():
        for n in [8192, 32768]:
            for case in ["tie", "saturated", "random"]:
                routing(n, case)
        for rows in [1, 2, 3, 4]:
            sequence(rows)
        check_depth()
        check_replica()
        check_tokens()
        idle_experts()
        check_auxiliary()
        check_mtp_ce()
    print("operators passed")
