"""The adapters' gradients against finite differences of the weighted loss (bf16 forward passes, so the comparison is
noisy: read the ratios, which should be near 1 for the larger steps).

  python3 scripts/check_lora.py --ckpt W.pt --tokenizer tokenizer.json --rollouts out/rl_smoke/rollouts_step1.jsonl
"""
import argparse, json
import numpy as np
import torch
from src.sample import Tokenizer
from rl.sampler import load_weights
from rl.rl_model import RLModel, TRAIN
from rl.lora import Lora
from rl.pack import pack, docs_info

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--rollouts", required=True)
a = ap.parse_args()
base = {}
master, bias, cfg, _ = load_weights(a.ckpt, base=base, keep=TRAIN)
tok = Tokenizer(json.load(open(a.tokenizer)))
model = RLModel(master, bias, cfg)
lora = Lora(cfg, base, master)
rng = np.random.default_rng(0)
docs = []
for l in list(open(a.rollouts))[:24]:
    r = json.loads(l)
    t = np.asarray(tok.encode("<user>" + r["problem"] + "<end_of_turn>" + r["text"]))[:2500]
    w = np.full(len(t), rng.choice([-0.75, 0.25, 0.5]), np.float32); w[:40] = 0
    docs.append((t, w, np.zeros(len(t), np.int64)))
batches = [(torch.from_numpy(x).cuda() for x in b[:3]) for b in pack(docs, 4096, 8)]
batches = [tuple(b) + (docs_info(rs, 4096, "cuda"),) for b, (_, _, _, _, rs) in zip(batches, pack(docs, 4096, 8))]
scale = 1e-4


def loss(backward=False):
    tot = 0.0
    if backward:
        model.zero_grad()
    for tk, tg, w, dc in batches:
        model.docs = dc
        nll = model.weighted(tk, tg, w, scale, backward=backward)
        tot += float((nll.double() * w.double()).sum()) * scale
    return tot


g = torch.Generator(device="cpu").manual_seed(1)
lora.b.copy_((torch.randn(lora.b.shape, generator=g) * 2e-3).cuda())
a0, b0 = lora.a.clone(), lora.b.clone()
lora.merge()
L0 = loss(True)
ga, gb = lora.grads(model.acc)
print(f"{len(batches)} micro-batches, loss {L0:.6f}, |grad a| {float(ga.norm()):.4e}, |grad b| {float(gb.norm()):.4e}")
gn = float((ga.pow(2).sum() + gb.pow(2).sum()).sqrt())
dirs = dict(gradient=(ga / gn, gb / gn), only_b=(torch.zeros_like(ga), gb / gb.norm()), only_a=(ga / ga.norm(), torch.zeros_like(gb)))
for name, (da, db) in dirs.items():
    pred = float((ga * da).sum() + (gb * db).sum())
    for t in (0.01, 0.03, 0.1):
        out = []
        for sgn in (1, -1):
            lora.a.copy_(a0 + sgn * t * da); lora.b.copy_(b0 + sgn * t * db)
            lora.merge()
            out.append(loss())
        fd = (out[0] - out[1]) / (2 * t)
        print(f"  direction {name}, step {t}: finite difference {fd:.4e}, gradient {pred:.4e}, ratio {fd / pred:.3f}", flush=True)
