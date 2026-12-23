"""Correctness: the fast path's loss and gradients against the autograd reference.

  python3 scripts/check.py small   # small shapes, fp32 exact comparison + bf16 backends
  python3 scripts/check.py heads   # fp32 exact comparison with a head count that is not a power of two (as the real 12)
  python3 scripts/check.py real    # real widths (d=768, 128 experts), 4 layers, bf16, the backends of this GPU
  python3 scripts/check.py real 0.05   # the same with attention scales around 0.05 instead of qk_scale_init: soft
                                       # attention, where bf16 rounding of the logits matters least
  python3 scripts/check.py small nogate  # any mode without the key-side value gate (attn_gate=0)
  python3 scripts/check.py small noqgate # any mode without the query-side value gate (attn_qgate=0)
  python3 scripts/check.py small nokda   # any mode with grouped-query attention in every layer (kda_ratio=0)
  python3 scripts/check.py heads kv1     # any mode without grouped-query attention (kv_ratio=1)
  python3 scripts/check.py small plaingate   # plain sigmoid expert gates (gate_norm=0)
  python3 scripts/check.py small fineres     # block attention residuals with a source per 2 sublayers (block_sublayers=2)
  python3 scripts/check.py real              # the main widths (d_model 1,024, heads of 128, 256 experts of 256), 4 layers
  python3 scripts/check.py real old          # the widths before 29 Nov (d_model 768, heads of 64, 128 experts of 384)
  python3 scripts/check.py real wide         # d_model 1,024 with the heads and experts of before 29 Nov
  python3 scripts/check.py small vnorm       # the depth mixes' values at unit rms (attnres_norm=1)
  python3 scripts/check.py small noloop      # any mode without the loop (loops=1; the default loops the middle half 3x)
  python3 scripts/check.py real deep         # the main widths at 16 layers: 32 layer passes, depth mixes of up to 17
                                             # sources (the kernels of four warps per row)
  python3 scripts/check.py real w20          # the 20-layer widths (22 Dec 2026): d_model 1,280, 10 heads (5 per key/value head), experts of 320
  python3 scripts/check.py real split        # the four-warps-per-row mix kernels for every depth mix
  python3 scripts/check.py small coarse      # attention residual blocks of 8 sublayers (block_sublayers=8)
  python3 scripts/check.py small norecomp    # KDA layers keep all their intermediates (recompute=0; default: computed again)
"""
import sys, time
import torch
from src.config import Config, tiny
from src.ref_model import init_params, ref_forward, PIN_BIAS
from src.fast_model import FastModel, ref_to_fast, fast_to_ref

mode = sys.argv[1] if len(sys.argv) > 1 else "small"
extra = sys.argv[2:]
gate = "nogate" not in extra
FLAGS = ("w20", "nogate", "plaingate", "kv1", "noqgate", "nokda", "fineres", "wide", "vnorm", "old", "noloop", "deep", "split", "coarse", "norecomp")
arch = dict(attn_gate=gate, gate_norm="plaingate" not in extra,
            kv_ratio=1 if "kv1" in extra else 4,                      # kv1: every query head with its own keys and values
            attn_qgate="noqgate" not in extra, kda_ratio=0 if "nokda" in extra else 3,
            block_sublayers=2 if "fineres" in extra else (8 if "coarse" in extra else 4),   # fineres: a residual source per 2 sublayers
            attnres_norm="vnorm" in extra, loops=1 if "noloop" in extra else 3,
            recompute="norecomp" not in extra)            # norecomp: KDA layers keep everything for the backward
dev = "cuda"
torch.manual_seed(0)
if mode == "small":
    cfg = tiny(n_layer=4, d_model=128, head_dim=32, n_head=4, n_expert=16, top_k=4, d_expert=64,
               vocab=1024, ctx=128, zero_init_out=False, kda_head_dim=32, **arch)      # layers 1-3 KDA, layer 4 GQA
    B = 4
elif mode == "heads":
    cfg = tiny(n_layer=4, d_model=192, head_dim=16, n_head=12, n_expert=16, top_k=4, d_expert=64,
               vocab=1024, ctx=128, zero_init_out=False, kda_head_dim=16, **arch)      # 12 query heads, 3 key/value heads
    B = 4
else:
    before = dict(head_dim=64, kda_head_dim=64, n_expert=128, d_expert=None) if ("old" in extra or "wide" in extra) else {}
    d = 768 if "old" in extra else (1280 if "w20" in extra else 1024)
    if before:
        before["d_expert"] = d // 2
    if "w20" in extra:                                         # w20: the 20-layer widths (d 1,280, 10 heads, 2 key/value heads, experts of 320)
        arch["kv_ratio"] = 5
    cfg = Config(n_layer=(20 if "w20" in extra else 16) if "deep" in extra else 4, d_model=d, ctx=128 if d >= 1024 else 512, zero_init_out=False, **before, **arch)     # the real widths, 4 layers
    B = 1
nums = [a for a in extra if a not in FLAGS]
qk_base = float(nums[0]) if nums else cfg.qk_scale_init
if "split" in extra:
    import src.cuda_ext as CX
    CX.lib().moek_set_split(1, 1)
print(f"layer passes {cfg.schedule} ({cfg.n_blocks} blocks)")
print(f"mode {mode}, KDA layers {[l + 1 for l in cfg.kda_layers]} ({cfg.n_kda_head} heads of {cfg.kda_head_dim}), GQA layers {[l + 1 for l in cfg.gqa_layers]}: "
      f"{cfg.n_head} query heads on {cfg.n_kv_head} key/value heads, value gate {'on' if gate else 'off'}, experts of width {cfg.d_expert}, "
      f"expert gates {'normalised' if cfg.gate_norm else 'plain sigmoid'}, attention scales around {qk_base:g}")
T = cfg.ctx
P = init_params(cfg, device=dev, seed=1)
for v in range(cfg.n_virtual):        # make every path carry gradient: random queries, uneven gains (every layer pass)
    P[f"gains.{v}"] += 0.3 * torch.randn_like(P[f"gains.{v}"])
for l in range(cfg.n_layer):
    if cfg.is_kda(l):                 # uneven filters, sharpnesses, gate biases and norm gains; larger gate logits
        P[f"kda_conv.{l}"] += 0.3 * torch.randn_like(P[f"kda_conv.{l}"])
        P[f"kda_alog.{l}"] += 0.3 * torch.randn_like(P[f"kda_alog.{l}"])
        P[f"kda_dt.{l}"] += 1.5 + torch.randn_like(P[f"kda_dt.{l}"])
        P[f"kda_gb.{l}"] += 0.5 * torch.randn_like(P[f"kda_gb.{l}"])
        P[f"kda_on.{l}"] += 0.2 * torch.randn_like(P[f"kda_on.{l}"])
        for n in ("f2", "g2"):
            P[f"kda_{n}.{l}"] *= 20
        P[f"kda_b.{l}"] *= 5
        continue
    P[f"qk_scale.{l}"] = qk_base * (1 + 0.25 * torch.randn_like(P[f"qk_scale.{l}"]))      # a different attention scale per head
    if gate:                                                                               # gates between about 0.1 and 0.9
        P[f"w_vg.{l}"] = 0.08 * torch.randn_like(P[f"w_vg.{l}"])
    if cfg.attn_qgate:
        P[f"w_qg.{l}"] = 0.08 * torch.randn_like(P[f"w_qg.{l}"])
P["final"] += 0.3 * torch.randn_like(P["final"])
bias = 0.05 * torch.randn(cfg.n_layer, cfg.n_expert, device=dev)
bias[:, :cfg.always_on] = PIN_BIAS                 # the always-on experts
tokens = torch.randint(0, cfg.vocab, (B, T), device=dev)
targets = torch.randint(0, cfg.vocab, (B, T), device=dev)


def reference(act):
    Pg = {k: v.clone().requires_grad_(True) for k, v in P.items()}
    st = {}
    loss = ref_forward(Pg, cfg, tokens, targets, bias, act=act, stats=st)
    loss.backward()
    return loss.item(), {k: v.grad for k, v in Pg.items()}, st


def fast(act, moe, attn, kern=None, split_on=None, kda=None):
    m = FastModel(cfg, device=dev, act=act, moe_backend=moe, attn_backend=attn, params=ref_to_fast(P, cfg), kda_backend=kda)
    m.kern = kern or m.kern
    m.split_on = m.split_on if split_on is None else split_on
    m.bias.copy_(bias)
    t0 = time.perf_counter()
    m.forward_backward(tokens, targets)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return m.loss_sum.item() / m.n_tokens, fast_to_ref({k: v.clone() for k, v in m.acc.items()}, cfg), m, dt


GROUPS = ("wte", "lm_head", "w_q", "w_k", "w_v", "w_o", "w_gu", "w_d", "router", "gains", "final")
if cfg.gqa_layers:
    GROUPS += ("qk_scale",) + (("w_vg",) if gate else ()) + (("w_qg",) if cfg.attn_qgate else ())
if cfg.kda_layers:
    GROUPS += ("kda_f1", "kda_f2", "kda_g1", "kda_g2", "kda_b", "kda_conv", "kda_alog", "kda_dt", "kda_gb", "kda_on")


def compare(name, loss, grads, ref_loss, ref_grads, groups=GROUPS):
    line = f"{name}: loss {loss:.6f} (ref {ref_loss:.6f}) | "
    worst = 1.0
    for g in groups:
        keys = [k for k in ref_grads if k == g or k.startswith(g + ".")]
        a = torch.cat([grads[k].flatten().float() for k in keys])
        b = torch.cat([ref_grads[k].flatten().float() for k in keys])
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        rel = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
        worst = min(worst, cos)
        line += f"{g} cos {cos:.5f} rel {rel:.1e} | "
    print(line, flush=True)
    return worst


ref32_loss, ref32, st = reference(torch.float32)
passes = torch.tensor([cfg.schedule.count(l) for l in range(cfg.n_layer)], device=dev)[:, None]     # a looped layer: once per pass
assert bool((st["counts"][:, :cfg.always_on] == B * T * passes).all()), "an always-on expert missed tokens"
print("reference fp32 loss", ref32_loss, "| counts max/mean", (st["counts"].max(1).values.float() / st["counts"].float().mean(1)).tolist(),
      "| max logit", st["maxlogit"].max().item())
cap = torch.stack([P[f"qk_scale.{l}"].abs() for l in cfg.schedule if not cfg.is_kda(l)]) * cfg.head_dim ** 0.5      # [GQA passes, H]
print("QK-norm: every head's largest logit is within its scale * sqrt(head_dim):", bool((st["maxlogit"] <= cap + 1e-3).all()),
      "| largest logit / cap over heads: %.3f" % (st["maxlogit"] / cap).max().item())
assert bool((st["maxlogit"] <= cap + 1e-3).all())
if mode in ("small", "heads"):
    loss, g, m, _ = fast(torch.float32, "torch", "sdpa")
    w = compare("fast fp32 (torch MoE, sdpa)", loss, g, ref32_loss, ref32)
    print("counts equal:", torch.equal(m.counts, st["counts"]))
    assert w > 0.9999, "fp32 fast path disagrees with the reference"
if mode == "heads":
    sys.exit(0)
if mode == "small":
    lt, gt, _, _ = fast(torch.bfloat16, "torch", "sdpa", kern="triton")
    lc, gc, mc, _ = fast(torch.bfloat16, "torch", "sdpa", kern="cuda")
    compare("bf16 CUDA kernels vs bf16 Triton kernels", lc, gc, lt, gt)
else:
    # moe None: the backend of this GPU (quack on Olivia and Modal; one cuBLAS product per expert on birget's A100)
    lt, gt, _, _ = fast(torch.bfloat16, None, "sdpa", kern="triton")
    lc, gc, mc, _ = fast(torch.bfloat16, None, "sdpa", kern="cuda")
    compare(f"bf16 ({mc.moe_backend}) CUDA kernels vs Triton kernels", lc, gc, lt, gt)
    if mc.moe_backend == "quack":
        l1, g1, _, _ = fast(torch.bfloat16, None, "sdpa", split_on=0)      # the same inputs, so only the order of the
        w = compare("expert weight gradients: always-on expert's rows in 16 groups vs in one", lc, gc, l1, g1, groups=("w_gu", "w_d"))   # fp32 sums differs
        assert w > 0.99999, "splitting the always-on expert's rows changes the expert weight gradients"
        del g1
del gt, gc, mc
if cfg.kda_layers and mode != "heads":    # the KDA kernels (scripts/check_kda.py tests each of them) against the same layers in
    moe = None if mode == "real" else "torch"                 # plain PyTorch: about as apart as bf16 is from fp32 below,
    lp, gp, _, _ = fast(torch.bfloat16, moe, "sdpa", kda="torch")       # since the kernels round their operands to bf16
    lk, gk, mk, _ = fast(torch.bfloat16, moe, "sdpa", kda="cuda")
    compare(f"bf16 KDA kernels ({mk.kda_backend}) vs KDA in PyTorch", lk, gk, lp, gp)
    del gp, gk, mk
refbf_loss, refbf, _ = reference(torch.bfloat16)
compare("reference bf16 vs fp32", refbf_loss, refbf, ref32_loss, ref32)
fa4 = torch.cuda.get_device_capability()[0] >= 9          # FlashAttention-4 has no backward for older GPUs (birget's A100)
combos = (("torch", "sdpa"),) if mode == "small" else ((None, "sdpa"),) + (((None, "fa4"),) if fa4 else ())
for moe, attn in combos:
    try:
        loss, g, m, dt = fast(torch.bfloat16, moe, attn)
        moe = m.moe_backend
        compare(f"fast bf16 ({moe}, {attn}) vs ref fp32", loss, g, ref32_loss, ref32)
        compare(f"fast bf16 ({moe}, {attn}) vs ref bf16", loss, g, refbf_loss, refbf)
        print(f"   first call {dt:.1f}s; finite: {all(torch.isfinite(v).all().item() for v in g.values())}")
        del g, m
    except Exception:
        import traceback; traceback.print_exc()
print("peak mem GB", torch.cuda.max_memory_allocated() / 1e9)
