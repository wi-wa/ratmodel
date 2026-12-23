"""quack's grouped products at expert widths 256 and 320 against PyTorch (the expert layer's forward and backward ops)."""
import torch, sys
from quack.gemm_interface import gemm, gemm_gated, gemm_add_inplace
torch.manual_seed(0)
dev = "cuda"
def err(a, b): return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
for h in (256, 320, 384):
    for tuned in ((True, False) if "tfirst" in sys.argv else (False, True)):
        d, E, N, R = 1280, 16, 4096, 4096 * 4
        tok = torch.randint(0, N, (R,), device=dev, dtype=torch.int32)
        cnt = torch.distributions.Multinomial(R, torch.ones(E)).sample().long()
        cu = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)]).to(dev).int()
        u = torch.randn(N, d, device=dev).bfloat16()
        w_gu = (torch.randn(E, d, 2 * h, device=dev) / d ** .5).bfloat16()
        w_d = (torch.randn(E, d, h, device=dev) / h ** .5).bfloat16()
        g = torch.randn(N, d, device=dev).bfloat16()
        span = list(zip(cu[:-1].tolist(), cu[1:].tolist()))
        X = u[tok.long()]
        # forward
        H = torch.empty(R, 2 * h, dtype=torch.bfloat16, device=dev); A = torch.empty(R, h, dtype=torch.bfloat16, device=dev)
        gemm_gated(u, w_gu, activation="swiglu", preact_out=H, postact_out=A, cu_seqlens_m=cu, A_idx=tok, tuned=tuned)
        Hr = torch.cat([X[a:b].float() @ w_gu[e].float() for e, (a, b) in enumerate(span)])
        Ar = torch.nn.functional.silu(Hr[:, 0::2]) * Hr[:, 1::2]
        Y = gemm(A, w_d.mT, cu_seqlens_m=cu, tuned=tuned)
        Yr = torch.cat([A[a:b].float() @ w_d[e].float().t() for e, (a, b) in enumerate(span)])
        # backward
        dA = gemm(g, w_d, cu_seqlens_m=cu, A_idx=tok, tuned=tuned)
        dAr = torch.cat([g[tok[a:b].long()].float() @ w_d[e].float() for e, (a, b) in enumerate(span)])
        dH = torch.randn(R, 2 * h, device=dev).bfloat16(); Ag = torch.randn(R, h, device=dev).bfloat16()
        dX = gemm(dH, w_gu.mT, cu_seqlens_m=cu, tuned=tuned)
        dXr = torch.cat([dH[a:b].float() @ w_gu[e].float().t() for e, (a, b) in enumerate(span)])
        acc_d = torch.zeros(E, d, h, device=dev); acc_gu = torch.zeros(E, d, 2 * h, device=dev)
        gemm_add_inplace(g.mT, Ag, acc_d, cu_seqlens_k=cu, A_idx=tok, tuned=tuned)
        gemm_add_inplace(u.mT, dH, acc_gu, cu_seqlens_k=cu, A_idx=tok, tuned=tuned)
        accdr = torch.stack([g[tok[a:b].long()].float().t() @ Ag[a:b].float() for e, (a, b) in enumerate(span)])
        accgr = torch.stack([X[a:b].float().t() @ dH[a:b].float() for e, (a, b) in enumerate(span)])
        r = dict(H=err(H, Hr), A=err(A, Ar), Y=err(Y, Yr), dA=err(dA, dAr), dX=err(dX, dXr), dW_d=err(acc_d, accdr), dW_gu=err(acc_gu, accgr))
        print(f"h {h} tuned {int(tuned)}: " + " | ".join(f"{k} {v:.1e}" for k, v in r.items()) + ("   ok" if max(r.values()) < 1e-2 else "   WRONG"), flush=True)
