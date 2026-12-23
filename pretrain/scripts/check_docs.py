"""Documents packed into a row (FastModel.docs: KDA state and filter history reset at a document's first chunk,
attention only within a document) are the same as each document in a row of its own. At the main widths (d_model
1,024, heads of 128; 4 layers looped, 4 without the loop), one micro-batch: the summed loss and every gradient of
the packed rows against the same documents one per row (padded after their end; the padding is not scored). The documents sit at other positions
in the packed rows, and RoPE, exact in relative position, rounds differently in bf16 at other absolute positions; the
attention's projections then differ by up to ~1% (30 Nov: w_qkv 6e-3, qk_scale 9e-3, where without the document
information everything differs by 0.9 to 1.0). Bound: under 3e-2 and at most a tenth of the difference without the
document information. The KDA kernels themselves are checked first, exactly: one layer's inputs for the same
documents packed (with the reset flags) and one per row must give the same outputs and gradients (bound 1e-3).

  python3 scripts/check_docs.py          (GH200: FlashAttention-4 varlen; A100: flex attention)"""
import torch
from src.config import Config
from src.fast_model import FastModel

import src.cuda_ext as C
torch.manual_seed(0)
ok = True
T = 1024

# ---- the KDA kernels: packed with reset flags against one document per row
d, D, H = 1024, 128, 8
lens = [37, 200, 113, 400, 150]                      # one row of T
starts, p = [], 0
for L in lens:
    starts.append(p); p += -(-L // 16) * 16
sep_rows = len(lens)
def kda_run(rows, place, rs):
    N = rows * T
    g = torch.Generator(device="cuda").manual_seed(5)
    P_ = torch.zeros(N, 3 * d, device="cuda", dtype=torch.bfloat16); F_ = torch.zeros(N, d, device="cuda", dtype=torch.bfloat16)
    BL = torch.zeros(N, H, device="cuda", dtype=torch.bfloat16); dO = torch.zeros(N, d, device="cuda", dtype=torch.bfloat16)
    for L, at in zip(lens, place):                   # the same values for a document wherever it is
        P_[at:at + L] = (0.5 * torch.randn(L, 3 * d, device="cuda", generator=g)).bfloat16()
        F_[at:at + L] = torch.randn(L, d, device="cuda", generator=g).bfloat16()
        BL[at:at + L] = torch.randn(L, H, device="cuda", generator=g).bfloat16()
        dO[at:at + L] = torch.randn(L, d, device="cuda", generator=g).bfloat16()
    gt = torch.Generator(device="cuda").manual_seed(6)
    taps = 0.3 * torch.randn(3 * d, 4, device="cuda", generator=gt); ealog = torch.ones(H, device="cuda"); dt = torch.zeros(d, device="cuda")
    qb, kb, kt, v, gamc, beta, rq, rk = C.kda_prep(P_, F_, BL, 0, taps, ealog, dt, T, D, 0.1, 1e-6, rs=rs)
    o, u, ck = C.kda_fwd(qb, kb, kt, v, gamc, beta, T, D, rs=rs)
    dqb, dkb, dkt, dv, dbeta, hc = C.kda_bwd(qb, kb, kt, gamc, beta, u, ck, dO, T, D, rs=rs)
    dP, dF, dbl, dtaps, ddt, dalog = C.kda_prep_bwd(P_, F_, rq, rk, beta, gamc, dqb, dkb, dkt, dv, hc, dbeta, taps, ealog, dt, T, D, 0.1, rs=rs)
    idx = torch.cat([torch.arange(at, at + L) for L, at in zip(lens, place)]).cuda()
    return dict(o=o[idx].float(), dP=dP[idx].float(), dF=dF[idx].float(), dbl=dbl[idx].float(), dtaps=dtaps, ddt=ddt, dalog=dalog)
rs = torch.zeros(T // 16, dtype=torch.uint8, device="cuda"); rs[torch.tensor(starts) // 16] = 1
a_ = kda_run(1, starts, rs)
b_ = kda_run(sep_rows, [j * T for j in range(sep_rows)], None)
c_ = kda_run(1, starts, None)
r = {k: float((a_[k] - b_[k]).norm() / b_[k].norm()) for k in a_}
rc = {k: float((c_[k] - b_[k]).norm() / b_[k].norm()) for k in c_}
good = max(r.values()) <= 1e-3 and max(rc.values()) > 1e-2
ok &= good
print("KDA kernels, packed with reset flags vs one document per row: " + ", ".join(f"{k} {v:.1e}" for k, v in r.items())
      + " | without the flags: " + ", ".join(f"{k} {v:.1e}" for k, v in rc.items()) + ("   ok" if good else "   FAIL"), flush=True)
for n_layer, loops in ((4, 3), (4, 1)):
    cfg = Config(n_layer=n_layer, d_model=1024, loops=loops, ctx=T)
    model = FastModel(cfg, seed=1)
    for k in ("w_o", "w_d"):                       # out-projections start at zero (zero_init_out): small ones instead
        model.master[k].normal_(0, 0.002)
    model.refresh_derived()
    pad = cfg.vocab - 1
    # two packed rows of documents (lengths not multiples of 16; each starts at a multiple of 16)
    lens = [[37, 200, 113, 400, 150], [512, 33, 300, 90]]
    docs, rows, starts = [], [], []
    for r, ls in enumerate(lens):
        x, y, m, p = [], [], [], 0
        for L in ls:
            t = torch.randint(0, cfg.vocab - 1, (L + 1,))
            docs.append(t)
            starts.append(r * T + p)
            x += t[:-1].tolist(); y += t[1:].tolist(); m += [1] * L
            fill = -L % 16
            x += [pad] * fill; y += [pad] * fill; m += [0] * fill
            p += L + fill
        assert p <= T
        x += [pad] * (T - p); y += [pad] * (T - p); m += [0] * (T - p)
        rows.append((x, y, m))
    X = torch.tensor([r[0] for r in rows], device="cuda"); Y = torch.tensor([r[1] for r in rows], device="cuda")
    M = torch.tensor([r[2] for r in rows], device="cuda", dtype=torch.bool)
    N = X.numel()
    rs = torch.zeros(N // 16, dtype=torch.uint8, device="cuda")
    rs[torch.tensor(starts) // 16] = 1
    cu = torch.tensor(starts + [N], dtype=torch.int32, device="cuda")
    packed_docs = dict(rs=rs, cu=cu, maxlen=int((cu[1:] - cu[:-1]).max()))
    # the same documents, one per row
    SX = torch.full((len(docs), T), pad, device="cuda"); SY = SX.clone(); SM = torch.zeros(len(docs), T, dtype=torch.bool, device="cuda")
    for j, t in enumerate(docs):
        L = len(t) - 1
        SX[j, :L], SY[j, :L], SM[j, :L] = t[:-1].cuda(), t[1:].cuda(), True

    def run(x, y, mask, dc):
        model.zero_grad()
        model.docs = dc
        model.forward_backward(x, y, int(mask.sum()), mask=mask.reshape(-1))
        model.docs = None
        torch.cuda.synchronize()
        return {k: v.clone() for k, v in model.acc.items()}, float(model.loss_sum)

    sep1, sep2 = run(SX, SY, SM, None), run(SX, SY, SM, None)
    pk = run(X, Y, M, packed_docs)
    ctl = run(X, Y, M, None)
    rel = lambda a, b: {k: ((a[k] - b[k]).norm() / b[k].norm().clamp_min(1e-30)).item() for k in b if b[k].norm() > 0}
    noise, diff, dctl = rel(sep2[0], sep1[0]), rel(pk[0], sep1[0]), rel(ctl[0], sep1[0])
    worst = max(diff, key=lambda k: diff[k] - 3 * noise[k])
    good = max(diff.values()) <= min(3e-2, 0.1 * max(dctl.values())) and abs(pk[1] - sep1[1]) <= 1e-4 * abs(sep1[1])
    control = max(dctl.values()) > 0.3
    print("   per parameter, packed vs separate | without documents: " + ", ".join(f"{k} {diff[k]:.0e}|{dctl[k]:.0e}" for k in sorted(diff)), flush=True)
    ok &= good and control
    print(f"{n_layer} layers, loops {loops}: loss packed {pk[1]:.4f}, separate {sep1[1]:.4f} / {sep2[1]:.4f}, packed without "
          f"documents {ctl[1]:.4f}; worst gradient {worst}: {diff[worst]:.1e} (separate twice: {noise[worst]:.1e}); largest "
          f"without documents: {max(dctl.values()):.1e}" + ("   ok" if good and control else "   FAIL"), flush=True)
print("ok" if ok else "FAILED")
