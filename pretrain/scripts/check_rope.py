"""The RoPE + QK-norm + value-gate kernels (src/kernels.py rope_fwd / rope_bwd) against plain PyTorch with autograd,
for several head layouts of grouped-query attention.

  python3 scripts/check_rope.py
"""
import types
import torch
from src import kernels as K
from src.ref_model import rope_tables, apply_rope, qk_norm

dev = "cuda"
torch.manual_seed(0)
worst = 0.0
for H, Hk, D, gated in ((4, 1, 32, True), (4, 4, 32, True), (6, 2, 32, True), (12, 3, 16, True), (12, 3, 64, True), (12, 3, 64, False)):
    cfg = types.SimpleNamespace(d_model=H * D, kv_dim=Hk * D, head_dim=D, n_head=H, n_kv_head=Hk, norm_eps=1e-6, rope_base=10000.0)
    B, T = 3, 40
    N, d, dk = B * T, H * D, Hk * D
    cos, sin = [t.contiguous() for t in rope_tables(cfg, T, dev)]
    x = torch.randn(N, d + 2 * dk, device=dev, requires_grad=True)
    tq = (2.0 + 0.5 * torch.randn(H, device=dev)).requires_grad_(True)
    gl = torch.randn(N, Hk, device=dev, requires_grad=True)                     # gate logits
    gate = torch.sigmoid(gl) if gated else None

    # reference
    xq, xk, xv = x.split((d, dk, dk), 1)
    q_ref, k_ref = qk_norm(apply_rope(xq.view(B, T, H, D), cos, sin), apply_rope(xk.view(B, T, Hk, D), cos, sin), tq, cfg.norm_eps)
    v_ref = xv.view(B, T, Hk, D) * (gate.view(B, T, Hk, 1) if gated else 1.0)
    # kernels
    q, k, v = torch.empty(B, T, H, D, device=dev), torch.empty(B, T, Hk, D, device=dev), torch.empty(B, T, Hk, D, device=dev)
    rq, rk = torch.empty(N, H, device=dev), torch.empty(N, Hk, device=dev)
    K.rope_fwd(x.detach(), cos, sin, tq.detach(), q, k, v, rq, rk, T, cfg, gate.detach() if gated else None)
    e_f = max(float((a - b).abs().max()) for a, b in ((q, q_ref), (k, k_ref), (v, v_ref)))
    dq, dk_, dv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)
    loss = (q_ref * dq).sum() + (k_ref * dk_).sum() + (v_ref * dv).sum()
    g_x, g_tq, g_gl = torch.autograd.grad(loss, (x, tq, gl), allow_unused=True)
    dx = torch.empty(N, d + 2 * dk, device=dev)
    sq, sg = torch.empty(N, H, device=dev), torch.empty(N, Hk, device=dev)
    K.rope_bwd(dq, dk_, dv, q, k, rq, rk, tq.detach(), cos, sin, dx, sq, T, cfg, gate.detach() if gated else None, v if gated else None,
               sg if gated else None)
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))
    e = dict(fwd=e_f, dq=rel(dx[:, :d], g_x[:, :d]), dk=rel(dx[:, d:d + dk], g_x[:, d:d + dk]), dv=rel(dx[:, d + dk:], g_x[:, d + dk:]),
             tq=rel(sq.sum(0) / tq.detach(), g_tq))
    if gated:
        e["gate"] = rel(sg, g_gl)
    worst = max(worst, *e.values())
    print(f"{H} query heads, {Hk} key/value heads of {D}, gate {'on' if gated else 'off'}: " + " ".join(f"{n} {val:.1e}" for n, val in e.items()), flush=True)
assert worst < 1e-4, "the RoPE kernels disagree with the reference"
print("ok")
