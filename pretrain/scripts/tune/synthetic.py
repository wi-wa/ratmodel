"""Synthetic test fixtures only. Exact full parameter shapes, including 256 experts.
Generate directly on the GPU to avoid CPU initialization for repeated ablations.
Distributed benchmark and quality runs always use the trainer's usual initializer.
"""

import math
import torch
from src.fast_model import FastModel, QUERY
from src.parallel import EXPERT


def build(c, seed, nonzero=False, attn_backend=None, retain=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    L, E, D, V, h = c.n_layer, c.n_expert, c.d_model, c.n_virtual, c.d_expert
    nk, na = len(c.kda_layers), len(c.gqa_layers)
    K, W = c.kda_head_dim, c.n_kda_head

    def full(*shape, value=0.0):
        return torch.full(shape, value, device="cuda", dtype=torch.float32)

    def rand(*shape, std=c.init_std):
        a = torch.empty(shape, device="cuda")
        for u in a if a.numel() > 2**31 - 1 else (a,):
            u.normal_(0, std, generator=g)
        return a

    def gates(*shape):
        return rand(*shape, std=0.003) if nonzero else full(*shape)

    out = c.init_std / math.sqrt(2 * L)
    dt = torch.exp(torch.rand(nk, D, generator=g, device="cuda") * math.log(100.0) + math.log(0.001))
    conv = gates(nk, 3 * D, c.kda_conv)
    conv[:, :, -1] += 1
    p = dict(
        wte=rand(c.vocab, D, std=c.emb_std),
        lm_head=rand(c.vocab, D),
        w_o=rand(L, D, D, std=out),
        w_gu=rand(L, E, D, 2 * h),
        w_d=rand(L, E, D, h, std=out),
        router=rand(L, E, D),
        gains=full(V, 4, D, value=1),
        final=full(2, D, value=1),
        w_qkv=rand(na, D + 2 * c.kv_dim, D),
        qk_scale=full(na, c.n_head, value=c.qk_scale_init),
        w_vg=gates(na, c.n_kv_head, D),
        w_qg=gates(na, c.n_head, D),
        kda_w=rand(nk, 3 * D + 2 * K + W, D),
        kda_f2=rand(nk, D, K),
        kda_g2=rand(nk, D, K),
        kda_conv=conv,
        kda_alog=gates(nk, W),
        kda_dt=dt + torch.log(-torch.expm1(-dt)),
        kda_gb=gates(nk, D),
        kda_on=full(nk, K, value=1),
    )
    p["gains"][:, QUERY::2] = gates(V, 2, D)
    p["final"][QUERY] = gates(D)
    m = FastModel(c, device="cuda", seed=seed, attn_backend=attn_backend, params=p)
    del p
    if not retain:
        for k in EXPERT:
            del m.master[k]
    torch.cuda.empty_cache()
    return m
