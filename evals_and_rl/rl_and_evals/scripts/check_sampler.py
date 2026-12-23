"""Sampler and FastDecoder (both bf16) against FastDecoder with fp32 activations, teacher-forced on the same sampled
tokens: difference of the log-probability of the token fed (what an RL step uses), mean and largest."""
import argparse, json, torch
from src.sample import Tokenizer
from src.fast_decode import FastDecoder
from rl.sampler import Sampler, load_weights
from rl.sampler2 import Sampler2

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--tokenizer", required=True)
ap.add_argument("--steps", type=int, default=192); ap.add_argument("--n", type=int, default=2)
a = ap.parse_args()
master, bias, cfg, _ = load_weights(a.ckpt)
m32 = {k: v.float() for k, v in master.items()}
tok = Tokenizer(json.load(open(a.tokenizer)))
qs = ["What is 12 + 19?", "A farmer has 17 sheep and buys 5 more every week for 6 weeks. How many sheep does he have then?",
      "Tom reads 30 pages a day. How long does a 450 page book take him?", "Why is the sky blue?"]
prompts = [tok.encode(f"<user>{q}<end_of_turn>\n think <assistant><think>") for q in qs]
n = a.n
rows = [p for p in prompts for _ in range(n)]
L = max(map(len, prompts)) + a.steps + 2
ref = FastDecoder(m32, bias, cfg, len(rows), L, act=torch.float32)
dec = {"FastDecoder bf16": FastDecoder(master, bias, cfg, len(rows), L, act=torch.bfloat16),
       "Sampler2 (fused, graph)": Sampler2(master, bias, cfg), "Sampler2 (fused, no graph)": Sampler2(master, bias, cfg, graph=False, adapt=False),
       "Sampler2 (budget 8 tiles)": Sampler2(master, bias, cfg, adapt=False)}
lr = ref.prefill(rows)
lg = {k: (d.start(prompts, n, a.steps + 1) if isinstance(d, Sampler2) else d.prefill(rows)) for k, d in dec.items()}
dec["Sampler2 (budget 8 tiles)"].Tb = [8] * cfg.n_virtual
gen = torch.Generator(device="cuda").manual_seed(0)
diff = {k: [] for k in dec}
for i in range(a.steps):
    nxt = torch.multinomial(torch.softmax(lr, -1), 1, generator=gen)
    lpr = torch.log_softmax(lr, -1).gather(1, nxt)
    for k in dec:
        diff[k].append((torch.log_softmax(lg[k], -1).gather(1, nxt) - lpr).abs()[:, 0])
    lr = ref.step(nxt[:, 0])
    for k, d in dec.items():
        lg[k] = d.step(nxt[:, 0])
for k, v in diff.items():
    v = torch.stack(v)
    h = a.steps // 2
    print(f"{k}: |logprob - fp32| of the sampled token: mean {v.mean():.4f}, max {v.max():.3f}; first half mean {v[:h].mean():.4f}, "
          f"second half {v[h:].mean():.4f}", flush=True)
