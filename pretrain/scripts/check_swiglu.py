"""The SwiGLU kernels of the expert layers against PyTorch in fp32: the forward (src/cuda/moek.cu swiglu_k, used by
FastModel when moe_backend is "torch") and the backward (dswiglu_k, used on every machine), at every expert width the
kernels are compiled for (h 384, 512, 256, 320, 64). (29 Nov 2026: at h 512 both had the [R, h] rows in another column order
than H's pairs; the 16-layer runs diverged from it. This check had only the forward at 384 and 64.)
python3 scripts/check_swiglu.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from src import cuda_ext as C

torch.manual_seed(0)
ok = True
for R, h, scale in ((851968, 384, 1.0), (1000, 384, 8.0), (4096, 64, 3.0), (17, 384, 1.0), (65536, 512, 1.0), (1000, 512, 8.0), (65536, 256, 1.0), (1000, 256, 8.0), (65536, 320, 1.0), (1000, 320, 8.0)):
    H = (scale * torch.randn(R, 2 * h, device="cuda")).to(torch.bfloat16)
    H[0, :8] = torch.tensor([100., -100., -100., 100., 0., 5., -90., 2.], device="cuda").to(torch.bfloat16)   # extremes
    A = torch.full((R, h), float("nan"), dtype=torch.bfloat16, device="cuda")
    C.swiglu(H, A)
    ref = (F.silu(H[:, 0::2].float()) * H[:, 1::2].float()).to(torch.bfloat16)
    d = (A.float() - ref.float()).abs()
    rel = (d / ref.float().abs().clamp_min(1e-3)).max().item()
    same = (A == ref).float().mean().item()
    good = bool(torch.isfinite(A.float()).all()) and rel < 1e-2
    ok &= good
    print(f"rows {R:7d}, width {h}: identical to PyTorch in {100 * same:.3f}% of values, largest relative difference {rel:.1e}   {'ok' if good else 'WRONG'}", flush=True)
# backward: dH = gate * dSwiGLU(H) * dA, Ag = gate * silu(g) * u, dgate = <silu(g) * u, dA>
for R, h in ((4096, 384), (4096, 512), (4096, 64), (17, 512), (4096, 256), (17, 256), (4096, 320), (17, 320)):
    H = torch.randn(R, 2 * h, device="cuda").to(torch.bfloat16)
    dA = torch.randn(R, h, device="cuda").to(torch.bfloat16)
    gate = torch.rand(R, device="cuda")
    dH = torch.empty_like(H); Ag = torch.empty_like(dA); dg = torch.empty(R, device="cuda")
    C.dswiglu(H, dA, gate, dH, Ag, dg)
    Hf = H.float().requires_grad_()
    post = F.silu(Hf[:, 0::2]) * Hf[:, 1::2]
    (post * dA.float() * gate[:, None]).sum().backward()
    refs = dict(dH=Hf.grad, Ag=post.detach() * gate[:, None], dgate=(post.detach() * dA.float()).sum(1))
    errs = {k: float((v.float() - refs[k]).norm() / refs[k].norm()) for k, v in dict(dH=dH, Ag=Ag, dgate=dg).items()}
    good = all(e < 1e-2 for e in errs.values())
    ok &= good
    print(f"backward, rows {R:5d}, width {h}: " + " | ".join(f"{k} {e:.1e}" for k, e in errs.items()) + f"   {'ok' if good else 'WRONG'}", flush=True)
assert ok, "the SwiGLU kernels disagree with PyTorch"
print("ok")
