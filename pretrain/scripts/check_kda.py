"""The KDA kernels (src/cuda/kda.cu) against the reference (src/ref_model.py: kda_inputs, kda_scan, kda_output) with
autograd. The kernels round their operands and outputs to bf16, so they agree to a few parts in a thousand.

  python3 scripts/check_kda.py           # the recurrence, the kernels around it, and one whole layer of the fast model
  python3 scripts/check_kda.py segments  # segmented recurrence for D=128, same thresholds
  python3 scripts/check_kda.py time      # also the recurrence's time at the main run's shape
"""
import sys, time
import torch
from src import cuda_ext as C
from src.config import Config, tiny
from src.fast_model import FastModel
from src.ref_model import kda_inputs, kda_output, kda_scan, l2_norm

dev = "cuda"
torch.manual_seed(0)
FLOOR = -5.0
bf = lambda t: t.to(torch.bfloat16)


def err(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def decayed(q, k, g):
    """What kda_prep hands the recurrence: qb, kb, kt (bf16 [N, H * D]) and exp(gam) at every chunk's last token, from
    q, k (bf16 values) and the log decays g, all [B, T, H, D]."""
    B, T, H, D = q.shape
    gam = g.double().view(B, T // 16, 16, H, D).cumsum(2)
    f = lambda t: bf(t.float()).reshape(B * T, H * D)
    e, ei = gam.exp().view(B, T, H, D), (-gam).exp().view(B, T, H, D)
    return f(q.double() * e), f(k.double() * e), f(k.double() * ei), gam[:, :, 15].exp().float().reshape(B * T // 16, H * D).contiguous()


ok = True
# ---- the recurrence: o, and the gradients of q, k, v, g and beta that follow from the kernel's (of qb, kb, kt, v, beta)
for name, (B, T, H, D), hard in (("3 chunks, heads of 64", (2, 48, 3, 64), False), ("8 chunks, heads of 64", (2, 128, 2, 64), False),
                                 ("heads of 32", (3, 64, 4, 32), False), ("fast decays, heads of 64", (2, 64, 2, 64), True),
                                 ("write strengths down to 0", (2, 64, 2, 64), "beta"), ("3 chunks, heads of 128", (2, 48, 3, 128), False),
                                 ("8 chunks, heads of 128", (2, 128, 2, 128), False), ("fast decays, heads of 128", (2, 64, 2, 128), True),
                                 ("strengths to 0, heads of 128", (2, 64, 2, 128), "beta"),
                                 ("8 chunks, heads of 128, QW 4", (2, 128, 2, 128), "qw4"), ("strengths to 0, 128, QW 4", (2, 64, 2, 128), "qw4beta")):
    # heads of 128: the forward's chain is a block of 8 warps for micro-batches of few chains (all of these), of 4
    # otherwise ("qw4"); the backward's always of 4
    C.lib().moek_kda_set_qw8(0 if isinstance(hard, str) and hard.startswith("qw4") else 100)
    hard = {"qw4": False, "qw4beta": "beta"}.get(hard, hard)
    q, k = (bf(l2_norm(torch.randn(B, T, H, D, device=dev), 1e-6)) for _ in range(2))
    v, do = bf(torch.randn(B, T, H, D, device=dev)), bf(torch.randn(B, T, H, D, device=dev))
    z = 1.5 * torch.randn(B, T, H, D, device=dev) - 2.0
    if hard is True:
        z[..., : D // 8] = 6.0              # key dimensions that decay at almost the floor for whole chunks
    g, beta = FLOOR * torch.sigmoid(z), torch.sigmoid(torch.randn(B, T, H, device=dev))
    if hard == "beta":                      # tokens that write nothing, or so little that the strength's square is 0 in fp32
        beta[:, 3::7], beta[:, 4::7], beta[:, 5::7] = 0.0, 1e-25, 1e-9
    leaves = [t.double().requires_grad_(True) for t in (q, k, v, g, beta)]
    o_ref, _ = kda_scan(*leaves)
    g_ref = torch.autograd.grad(o_ref, leaves, do.double())
    qb, kb, kt, gamc = decayed(q, k, g)
    flat = lambda t: t.reshape(B * T, -1).contiguous()
    span = 2 if D == 128 and "segments" in sys.argv else 0
    if span:
        args = (qb, kb, kt, flat(v), gamc, flat(beta), T, span)
        first, _, seeds = C.kda_segment_fwd(*args)
        o, u, ck = C.kda_segment_fwd(*args, restart=seeds)
        assert torch.equal(first, o)
    else:
        o, u, ck = C.kda_fwd(qb, kb, kt, flat(v), gamc, flat(beta), T, D)
    dqb, dkb, dkt, dv, dbeta, hc = C.kda_bwd(qb, kb, kt, gamc, flat(beta), u, ck, flat(do), T, D, span=span)
    e = g.double().view(B, T // 16, 16, H, D).cumsum(2).exp().view(B, T, H, D)
    r4 = lambda t: t.double().view(B, T, H, D)
    dgam = k.double() * e * r4(dkb) + q.double() * e * r4(dqb) - k.double() / e * r4(dkt)
    dg = dgam.view(B, T // 16, 16, H, D).flip(2).cumsum(2).flip(2) + hc.double().view(B, T // 16, 1, H, D)
    # (dbeta is compared as the gradient of the strength's logit over (1 - beta): where beta's square is 0 in fp32 the
    # kernel gives 0 for dbeta, which is what the logit gets)
    rows = [("o", err(o, o_ref)), ("dq", err(e * r4(dqb), g_ref[0])), ("dk", err(e * r4(dkb) + r4(dkt) / e, g_ref[1])), ("dv", err(dv, g_ref[2])),
            ("dg", err(dg, g_ref[3])), ("dbeta", err(dbeta.view_as(beta) * beta, g_ref[4] * beta))]
    good = all(x < 3e-2 for _, x in rows) and all(bool(torch.isfinite(t.float()).all()) for t in (o, dqb, dkb, dkt, dv, dbeta, hc))
    ok &= good
    C.lib().moek_kda_set_qw8(100)
    print(f"recurrence, {name:26s}: " + " | ".join(f"{n} {x:.1e}" for n, x in rows) + ("   ok" if good else "   WRONG"), flush=True)

# ---- around the recurrence: kda_prep and kda_out with their gradients
for cfg, B, T in ((tiny(n_layer=4, d_model=128, head_dim=32, n_head=4, kda_head_dim=32), 3, 48), (Config(n_layer=12, head_dim=64, kda_head_dim=64), 2, 48), (Config(head_dim=64, kda_head_dim=64), 2, 48), (Config(), 2, 48), (Config(n_layer=20, kv_ratio=5), 2, 48), (Config(n_layer=12, head_dim=64, kda_head_dim=32), 2, 32)):
    d, Hd, D, N = cfg.d_model, cfg.n_kda_head, cfg.kda_head_dim, B * T
    P, F, BL = bf(0.6 * torch.randn(N, 3 * d, device=dev)), bf(2 * torch.randn(N, d, device=dev)), bf(1.5 * torch.randn(N, 7 + Hd, device=dev))
    taps = (0.5 * torch.randn(3 * d, 4, device=dev) + torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)).contiguous()
    alog, dt = 0.3 * torch.randn(Hd, device=dev), torch.randn(d, device=dev) - 2.0
    ealog = alog.exp().contiguous()
    leaves = [t.float().requires_grad_(True) for t in (P, F, BL[:, 7:].contiguous(), taps, alog, dt)]
    q, k, v, g, beta = kda_inputs(cfg, (*leaves[0].split(d, 1), leaves[1], leaves[2]), leaves[3], leaves[4], leaves[5], torch.bfloat16, (B, T))
    gam = g.view(B, T // 16, 16, Hd, D).cumsum(2)
    e, ei = gam.exp().view(B, T, Hd, D), (-gam).exp().view(B, T, Hd, D)
    ref = [(q * e).reshape(N, d), (k * e).reshape(N, d), (k * ei).reshape(N, d), v.reshape(N, d), gam[:, :, 15].exp().reshape(N // 16, d), beta.reshape(N, Hd)]
    got = C.kda_prep(P, F, BL, 7, taps, ealog, dt, T, D, cfg.kda_floor, cfg.norm_eps)
    rows = [(n, err(a, b)) for n, a, b in zip(("qb", "kb", "kt", "v", "gamc", "beta"), got, ref)]
    # random gradients of qb, kb, kt, v, beta, and a random hc: the gradient of gam at every chunk's last token
    cot = [bf(torch.randn(N, d, device=dev)) for _ in range(4)] + [torch.randn(N // 16, d, device=dev), torch.randn(N, Hd, device=dev)]
    g_ref = torch.autograd.grad(ref[:4] + [gam[:, :, 15].reshape(N // 16, d), ref[5]], leaves, [c.float() for c in cot])
    back = C.kda_prep_bwd(P, F, got[6], got[7], got[5], got[4], cot[0], cot[1], cot[2], cot[3], cot[4], cot[5], taps, ealog, dt, T, D, cfg.kda_floor)
    rows += [(n, err(a, b)) for n, a, b in zip(("dP", "dF", "db", "dtaps", "ddt", "dalog"), back, g_ref[:4] + (g_ref[5], g_ref[4]))]
    O, GLG = bf(torch.randn(N, d, device=dev) * torch.rand(N, 1, device=dev)), bf(1.5 * torch.randn(N, d, device=dev))
    gb, on, dy = 0.5 * torch.randn(d, device=dev), 1 + 0.2 * torch.randn(D, device=dev), bf(torch.randn(N, d, device=dev))
    lo = [t.float().requires_grad_(True) for t in (O, GLG, gb, on)]
    y_ref = kda_output(cfg, lo[0].view(N, Hd, D), lo[1], lo[2], lo[3])
    go_ref = torch.autograd.grad(y_ref, lo, dy.float())
    Y, RO = C.kda_out(O, GLG, gb, on, D, cfg.norm_eps)
    rows += [("y", err(Y, y_ref))] + [(n, err(a, b)) for n, a, b in zip(("dO", "dGL", "dgb", "don"), C.kda_out_bwd(dy, O, GLG, RO, gb, on, D), go_ref)]
    good = all(x < 6e-3 for _, x in rows)
    ok &= good
    print(f"around the recurrence, d {d}, heads of {D}: " + " | ".join(f"{n} {x:.1e}" for n, x in rows) + ("   ok" if good else "   WRONG"), flush=True)

# ---- one KDA layer of the fast model, by the kernels and in PyTorch: its output, the gradient of its input and of
# every parameter (the whole model turns bf16 rounding into large gradient differences: scripts/check.py; one layer does not)
for cfg, B in ((tiny(n_layer=4, d_model=128, head_dim=32, n_head=4, n_expert=16, top_k=4, d_expert=64, vocab=1024, ctx=64, kda_head_dim=32, zero_init_out=False), 3),
               (Config(n_layer=12, head_dim=64, kda_head_dim=64, n_expert=4, top_k=2, vocab=1024, ctx=64, zero_init_out=False), 2),
               (Config(n_layer=16, head_dim=64, kda_head_dim=64, n_expert=4, top_k=2, vocab=1024, ctx=64, zero_init_out=False), 2),
               (Config(n_layer=16, n_expert=4, top_k=2, vocab=1024, ctx=64, zero_init_out=False), 2),
               (Config(n_layer=20, kv_ratio=5, n_expert=4, top_k=2, vocab=1024, ctx=64, zero_init_out=False), 2)):
    T, d = cfg.ctx, cfg.d_model
    if "segments" in sys.argv:
        cfg.kda_segments = 2
    res = {}
    for backend in ("torch", "cuda"):
        torch.manual_seed(5)
        m = FastModel(cfg, device=dev, seed=3, kda_backend=backend)
        for name, scale in (("kda_conv", 0.3), ("kda_alog", 0.3), ("kda_dt", 1.0), ("kda_gb", 0.5), ("kda_on", 0.2)):
            m.master[name] += scale * torch.randn_like(m.master[name])
        m.master["kda_f2"] *= 20; m.master["kda_g2"] *= 20
        m.master["kda_w"][:, -cfg.n_kda_head:] *= 5
        m.refresh_derived()
        x = torch.randn(B * T, d, device=dev)
        x = bf(x / x.square().mean(-1, keepdim=True).sqrt())
        gup = bf(0.01 * torch.randn(B * T, d, device=dev))
        out = torch.empty(B * T, d, dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            kept = m._kda_fwd(0, x, B, T, out, None)
            du = m._kda_bwd(0, x, gup, kept, B, T)
        res[backend] = dict(out=out.float(), du=du.float(), **{n: m.acc[n][0].clone() for n in m.acc if n.startswith("kda") or n == "w_o"},
                            track=m.kda_track[0].clone())
    rows = [(n, err(res["cuda"][n], res["torch"][n])) for n in res["torch"]]
    # track: the decay statistic, by design the 16th root of a chunk's decay with the kernels and every token's in PyTorch
    good = all(x < (2e-1 if n == "track" else 5e-2) for n, x in rows)
    ok &= good
    print(f"one KDA layer, kernels vs PyTorch, d {d}: " + " | ".join(f"{n} {x:.1e}" for n, x in rows) + ("   ok" if good else "   WRONG"), flush=True)
assert ok, "the KDA kernels disagree with the reference"

timing = [a for a in sys.argv[1:] if a.startswith("time")]
if timing:
    T, H, D = (4096, 8, 128) if "d128" in sys.argv else (1664, 12, 64)
    # rows of the micro-batch: by default 8 (a chain per GPU core at most) and 64 (the main run's); time=8,16,.. for others
    for rows, qw8 in [(r, b) for r in ([int(x) for x in timing[0].split("=")[1].split(",")] if "=" in timing[0] else (8, 64))
                      for b in ((100, 0) if D == 128 else (100,))]:
        C.lib().moek_kda_set_qw8(qw8)
        N = rows * T
        q, k = (bf(l2_norm(torch.randn(rows, T, H, D, device=dev), 1e-6)) for _ in range(2))
        v, do = bf(torch.randn(N, H * D, device=dev)), bf(torch.randn(N, H * D, device=dev))
        g, beta = FLOOR * torch.sigmoid(1.5 * torch.randn(rows, T, H, D, device=dev) - 2.0), torch.sigmoid(torch.randn(N, H, device=dev))
        qb, kb, kt, gamc = decayed(q, k, g)
        tf, tb = [], []
        for it in range(10):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            o, u, ck = C.kda_fwd(qb, kb, kt, v, gamc, beta, T, D)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            C.kda_bwd(qb, kb, kt, gamc, beta, u, ck, do, T, D)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            if it >= 2:
                tf.append(t1 - t0); tb.append(t2 - t1)
        qw = (8 if rows * H < qw8 else 4) if D == 128 else 1
        print(f"{rows * H} chains of {T} tokens ({H} heads of {D}, {qw} warps per chain in the forward): forward {1e3 * min(tf):.2f} ms, "
              f"backward {1e3 * min(tb):.2f} ms", flush=True)
    C.lib().moek_kda_set_qw8(100)
print("ok")
