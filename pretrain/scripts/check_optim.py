"""Optimizer check at real widths: fused expert kernels vs the plain torch implementation, and orthogonality.

  python3 scripts/check_optim.py
"""
import torch
from src.config import Config
from src.fast_model import FastModel
from src.optim import Optimizer, newton_schulz_tall, orthogonalize

dev = "cuda"
cfg = Config(n_layer=2, loops=1, block_sublayers=4, d_model=1024, n_expert=32, vocab=4096, total_steps=100, warmup_steps=10, zero_init_out=False)
torch.manual_seed(0)
res = {}
for fused in (False, True):
    torch.manual_seed(0)
    model = FastModel(cfg, device=dev, seed=3)
    opt = Optimizer(model, cfg, fused=fused)
    for step in range(3):
        g = torch.Generator(device=dev).manual_seed(100 + step)
        for k, v in model.acc.items():
            v.copy_(torch.randn(v.shape, generator=g, device=dev) * 1e-6)
        model.counts.fill_(100)
        model.counts[0, 5] = 0                  # one idle expert
        model.n_tokens = 1
        st = opt.step()
    res[fused] = ({k: v.clone() for k, v in model.master.items()}, {k: v.float().clone() for k, v in opt.mom.items()},
                  {k: v.float().clone() for k, v in model.work.items()})
    print("fused", fused, "stats", {k: v for k, v in st.items() if k in ("idle_experts", "lr", "qk_temp_max")})
for k in res[False][0]:
    a, b = res[False][0][k], res[True][0][k]
    print(f"master {k:8s} rel diff {((a-b).norm()/a.norm()).item():.2e}")
for k in res[False][1]:
    a, b = res[False][1][k], res[True][1][k]
    print(f"momentum {k:8s} rel diff {((a-b).norm()/a.norm().clamp_min(1e-30)).item():.2e}")
m0 = FastModel(cfg, device=dev, seed=3).master
for k in ("w_gu", "w_d"):
    upd_a, upd_b = res[False][0][k] - m0[k], res[True][0][k] - m0[k]
    print(f"total update {k}: cos {torch.nn.functional.cosine_similarity(upd_a.flatten(), upd_b.flatten(), dim=0).item():.5f}, "
          f"idle expert moved: {bool((res[True][0][k][0, 5] != m0[k][0, 5]).any().item())}, "
          f"work==master(bf16): {bool((res[True][2][k] == res[True][0][k].to(torch.bfloat16).float()).all().item())}")
# orthogonality of the NS output
U = (torch.randn(64, 768, cfg.d_expert, device=dev) * 1e-7).to(torch.bfloat16)
ss = U.float().square().sum((1, 2))
O = newton_schulz_tall(U, ss, 5).float()
sv = torch.linalg.svdvals(O)
print("NS tall singular values: min %.3f max %.3f mean %.3f" % (sv.min().item(), sv.max().item(), sv.mean().item()))
O2 = orthogonalize(U.transpose(1, 2).float(), 5).float()
sv2 = torch.linalg.svdvals(O2)
print("NS wide singular values: min %.3f max %.3f mean %.3f" % (sv2.min().item(), sv2.max().item(), sv2.mean().item()))
print("tall vs wide cos", torch.nn.functional.cosine_similarity(O.flatten(), O2.transpose(1, 2).flatten(), dim=0).item())
Ug = (torch.randn(8, 768, cfg.d_expert, device=dev) * torch.logspace(0, -3, cfg.d_expert, device=dev)).to(torch.bfloat16)   # uneven spectrum
sv = torch.linalg.svdvals(newton_schulz_tall(Ug, Ug.float().square().sum((1, 2)), 5).float())
print("uneven spectrum: singular values min %.3f max %.3f mean %.3f" % (sv.min().item(), sv.max().item(), sv.mean().item()))

# Learning-rate knobs: doubling one knob doubles that module's step (and decay) and leaves every other module alone
base = dict(n_layer=4, d_model=1024, n_expert=32, vocab=4096, total_steps=100, warmup_steps=10, zero_init_out=False)
# (layers 1 to 3 are KDA layers, layer 4 a grouped-query attention layer: W_o is counted for each kind apart)
MODULES = dict(attn=("w_qkv", "w_o of GQA layers", "w_vg", "w_qg", "qk_scale"),
               kda=("kda_w", "kda_f2", "kda_g2", "w_o of KDA layers", "kda_conv", "kda_alog", "kda_dt", "kda_gb", "kda_on"),
               mlp=("w_gu", "w_d"), router=("router",), emb=("wte",), unemb=("lm_head",), attnres=("gains", "final"), bias=("bias",))


def one_step(**kw):
    c = Config(**base, **kw)
    model = FastModel(c, device=dev, seed=3)
    opt = Optimizer(model, c)
    g = torch.Generator(device=dev).manual_seed(7)
    for k, v in model.acc.items():
        v.copy_(torch.randn(v.shape, generator=g, device=dev) * 1e-6)
    model.counts.copy_((torch.arange(c.n_expert, device=dev) * 7 % 13 + 50).expand(c.n_layer, -1))
    model.n_tokens = 1
    before = dict({k: v.clone() for k, v in model.master.items()}, bias=model.bias.clone())
    opt.step()
    after = dict(model.master, bias=model.bias)
    moved = {k: (after[k] - before[k]).double() for k in before}
    for kind, layers in (("GQA", c.gqa_layers), ("KDA", c.kda_layers)):
        moved[f"w_o of {kind} layers"] = moved["w_o"][layers]
    del moved["w_o"]
    return {k: v.norm().item() for k, v in moved.items()}, model.bias


ref_step, b = one_step()
print("always-on expert keeps its selection bias:", bool((b[:, :cfg.always_on] == 1e4).all().item()),
      "| routed biases moved:", bool((b[:, cfg.always_on:] != 0).any().item()))
ok = True
for mod, names in MODULES.items():
    d2, _ = one_step(**{f"lr_{mod}_knob": 2.0})
    ratios = {k: d2[k] / ref_step[k] for k in ref_step}
    good = all(abs(r - (2.0 if k in names else 1.0)) < 0.02 for k, r in ratios.items())
    ok &= good
    print(f"lr_{mod}_knob=2: " + " ".join(f"{k} x{r:.3f}" for k, r in ratios.items()) + ("  ok" if good else "  WRONG"))
assert ok, "a learning-rate knob moved the wrong module"

# norm_gain=0: the pre-norm gains (row 0 and 2 of gains, row 0 of final) stay where they are; the depth queries move
c = Config(**base, norm_gain=False)
model = FastModel(c, device=dev, seed=3)
opt = Optimizer(model, c)
g = torch.Generator(device=dev).manual_seed(7)
for k, v in model.acc.items():
    v.copy_(torch.randn(v.shape, generator=g, device=dev) * 1e-6)
model.counts.fill_(100); model.n_tokens = 1
g0, f0 = model.master["gains"].clone(), model.master["final"].clone()
opt.step()
dg, df = (model.master["gains"] - g0).abs().amax(-1), (model.master["final"] - f0).abs().amax(-1)       # [L, 4], [2]
frozen = bool((dg[:, [0, 2]] == 0).all() and df[0] == 0)
moved = bool((dg[:, [1, 3]] > 0).all() and (df[1:] > 0).all())
print("norm_gain=0: pre-norm gains unchanged:", frozen, "| depth queries moved:", moved)
assert frozen and moved
