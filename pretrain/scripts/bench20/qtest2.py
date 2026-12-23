"""What quack's autotuning does to gemm_add_inplace's output on the first (tuning) call, and whether later calls add once."""
import torch
from quack.gemm_interface import gemm_add_inplace
torch.manual_seed(0)
dev = "cuda"
for h in (256, 320):
    d, E, N, R = 1280, 16, 4096, 4096 * 4
    tok = torch.randint(0, N, (R,), device=dev, dtype=torch.int32)
    cnt = torch.distributions.Multinomial(R, torch.ones(E)).sample().long()
    cu = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)]).to(dev).int()
    span = list(zip(cu[:-1].tolist(), cu[1:].tolist()))
    g = torch.randn(N, d, device=dev).bfloat16(); Ag = torch.randn(R, h, device=dev).bfloat16()
    ref = torch.stack([g[tok[a:b].long()].float().t() @ Ag[a:b].float() for a, b in span])
    for call in range(3):
        acc = torch.zeros(E, d, h, device=dev)
        gemm_add_inplace(g.mT, Ag, acc, cu_seqlens_k=cu, A_idx=tok, tuned=True)
        f = float((acc * ref).sum() / (ref * ref).sum())
        cos = float((acc * ref).sum() / (acc.norm() * ref.norm()))
        res = float((acc - f * ref).norm() / (f * ref).norm())
        print(f"h {h}, call {call + 1}: acc = {f:.2f} x the gradient (cos {cos:.6f}, rest {res:.1e})", flush=True)
