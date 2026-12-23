"""Check the normalized embedding kernel, repeated-token gradients, and the input-only decay switch on a GPU."""
import torch

from src.config import tiny
from src.fast_model import FastModel
from src.kernels import emb_rms
from src.optim import Optimizer
from src.ref_model import token_embedding

torch.manual_seed(0)
cfg = tiny(norm_eps=3e-7, lr=0.02)
ids = torch.tensor([0, 1, 2, 1, 0, 1, 3], device="cuda")
for dtype in (torch.float32, torch.bfloat16):
    w = (0.1 * torch.randn(5, 768, device="cuda")).to(dtype)
    w[0].zero_()
    w[1].mul_(0.001)
    raw = w.float().requires_grad_()
    ref = torch.nn.functional.rms_norm(raw[ids], (768,), eps=cfg.norm_eps)
    g = torch.randn_like(ref).to(dtype)
    (ref * g.float()).sum().backward()
    y = torch.empty_like(g)
    emb_rms(w, ids, y, cfg.norm_eps)
    torch.testing.assert_close(y.float(), ref.detach().to(dtype).float(), rtol=0.008 if dtype == torch.bfloat16 else 2e-6, atol=1e-7)
    torch.testing.assert_close(token_embedding(w, ids, cfg).float(), y.float(), rtol=0.008 if dtype == torch.bfloat16 else 2e-6, atol=1e-7)
    dx = torch.empty_like(ref)
    emb_rms(w, ids, dx, cfg.norm_eps, grad=g)
    dw = torch.zeros_like(raw).index_add_(0, ids, dx)
    torch.testing.assert_close(dw, raw.grad, rtol=2e-5, atol=1e-3)

model = FastModel(cfg)
opt = Optimizer(model, cfg)
emb, head = (model.master[k].clone() for k in ("wte", "lm_head"))
model.counts.fill_(1)
opt.step()
assert torch.equal(model.master["wte"], emb)
expected = head * (1 - cfg.weight_decay * opt.lr_at(0) * cfg.lr_unemb_knob)
assert torch.equal(model.master["lm_head"], expected) and not torch.equal(head, expected)
print("Embedding forward, backward and input-only decay check passed.")
