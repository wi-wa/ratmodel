"""The sampler's forward pass (src/sample.py: fp32, keys and values kept) against the reference forward pass.

  python3 scripts/check_sample.py

A small random model with every path live. The same tokens go through the reference in one piece and through the
sampler in pieces (a prompt, then single positions, then three at a time); the logits must agree.
"""
import sys
import types
import torch
from src.config import tiny
from src.ref_model import init_params, ref_forward, PIN_BIAS
from src.fast_model import ref_to_fast
from src.sample import Decoder, complete, gumbel

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
gate = "nogate" not in sys.argv[1:]                 # python3 scripts/check_sample.py nogate: without the value gate
arch = dict(gate_norm="plaingate" not in sys.argv[1:],
            attn_qgate="noqgate" not in sys.argv[1:],           # noqgate: without the query-side value gate
            kda_ratio=0 if "nokda" in sys.argv[1:] else 3)      # nokda: grouped-query attention in every layer
cfg = tiny(n_layer=4, d_model=128, head_dim=32, n_head=4, n_expert=16, top_k=4, d_expert=64, vocab=1024, ctx=128,
           zero_init_out=False, attn_gate=gate, kda_head_dim=32, **arch)
P = init_params(cfg, device=dev, seed=1)
for v in range(cfg.n_virtual):        # random depth queries, uneven gains (every layer pass)
    P[f"gains.{v}"] += 0.3 * torch.randn_like(P[f"gains.{v}"])
for l in range(cfg.n_layer):
    if cfg.is_kda(l):
        P[f"kda_conv.{l}"] += 0.3 * torch.randn_like(P[f"kda_conv.{l}"])
        P[f"kda_dt.{l}"] += 1.5 + torch.randn_like(P[f"kda_dt.{l}"])
        P[f"kda_gb.{l}"] += 0.5 * torch.randn_like(P[f"kda_gb.{l}"])
        for n in ("f2", "g2"):
            P[f"kda_{n}.{l}"] *= 20
        continue
    P[f"qk_scale.{l}"] += 0.5 * torch.randn_like(P[f"qk_scale.{l}"])
    if gate:
        P[f"w_vg.{l}"] = 0.08 * torch.randn_like(P[f"w_vg.{l}"])
    if cfg.attn_qgate:
        P[f"w_qg.{l}"] = 0.08 * torch.randn_like(P[f"w_qg.{l}"])
P["final"] += 0.3 * torch.randn_like(P["final"])
bias = 0.05 * torch.randn(cfg.n_layer, cfg.n_expert, device=dev)
bias[:, :cfg.always_on] = PIN_BIAS
B, T = 2, 40
tokens = torch.randint(0, cfg.vocab, (B, T), device=dev)
stats = {}
with torch.no_grad():
    ref_forward(P, cfg, tokens, tokens, bias, act=torch.float32, stats=stats)
ref = stats["logits"].view(B, T, -1)

model = types.SimpleNamespace(master=ref_to_fast(P, cfg), bias=bias)
dec = Decoder(model, cfg, B, T)
got = [dec.step(tokens[:, :17], last_only=False)]
for a in range(17, 25):
    got.append(dec.step(tokens[:, a:a + 1], last_only=False))
for a in range(25, T, 3):
    got.append(dec.step(tokens[:, a:a + 3], last_only=False))
got = torch.cat(got, 1)
err = float((got - ref).abs().max())
print(f"sampler logits vs reference: max abs difference {err:.2e} (logits up to {float(ref.abs().max()):.2f})")
assert err < 1e-3, "the sampler's forward pass differs from the reference"

noise = gumbel(7, 12, cfg.vocab).to(dev)
greedy, sampled = complete(model, cfg, tokens[0, :9].tolist(), cfg.vocab - 1, noise, n_new=12)
dec = Decoder(model, cfg, 1, T)
want = []
logits = dec.step(tokens[:1, :9])
for i in range(12):
    want.append(int(logits[0].argmax()))
    if want[-1] == cfg.vocab - 1:
        want.pop()
        break
    logits = dec.step(torch.tensor([[want[-1]]], device=dev))
print("greedy completion equals step-by-step argmax:", greedy == want, "| sampled differs from greedy:", sampled != greedy)
assert greedy == want
print("ok")
