"""FlashAttention-4 with grouped-query attention (12 query heads on 3 key/value heads) against plain PyTorch:
the output, and the gradients of q, k and v that its backward call returns.

  python3 scripts/check_attn.py
"""
import torch
import torch.nn.functional as F
from flash_attn.cute.interface import _flash_attn_fwd, _flash_attn_bwd

dev = "cuda"
torch.manual_seed(0)
for H, Hk, D, T in ((12, 3, 64, 256), (12, 12, 64, 256), (4, 1, 64, 256)):
    B, rep = 2, H // Hk
    q = torch.randn(B, T, H, D, device=dev).mul_(0.5)
    k = torch.randn(B, T, Hk, D, device=dev).mul_(0.5)
    v = torch.randn(B, T, Hk, D, device=dev)
    do = torch.randn(B, T, H, D, device=dev)
    qr, kr, vr = (t.clone().requires_grad_(True) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(qr.transpose(1, 2), kr.transpose(1, 2).repeat_interleave(rep, 1),
                                         vr.transpose(1, 2).repeat_interleave(rep, 1), is_causal=True).transpose(1, 2)
    g = torch.autograd.grad(ref, (qr, kr, vr), do)
    print(f"{H} query heads on {Hk} key/value heads | autograd gradients contiguous: {[t.is_contiguous() for t in g]}")
    qb, kb, vb, dob = (t.to(torch.bfloat16) for t in (q, k, v, do))
    o, lse = _flash_attn_fwd(qb, kb, vb, causal=True, return_lse=True)[:2]
    dq, dk, dv = _flash_attn_bwd(qb, kb, vb, o, dob, lse, causal=True)[:3]
    rel = lambda a, b: float((a.float() - b).norm() / b.norm())
    print(f"   FlashAttention-4: output shape {tuple(o.shape)}, gradient shapes {tuple(dq.shape)} {tuple(dk.shape)} {tuple(dv.shape)}, "
          f"contiguous {[t.is_contiguous() for t in (dq, dk, dv)]}")
    print(f"   relative difference from PyTorch (bf16 against fp32): output {rel(o, ref.detach()):.1e} | dq {rel(dq, g[0]):.1e} | "
          f"dk {rel(dk, g[1]):.1e} | dv {rel(dv, g[2]):.1e}", flush=True)
print("done")
