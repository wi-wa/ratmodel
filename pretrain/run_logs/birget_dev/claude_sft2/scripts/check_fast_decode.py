"""src/fast_decode.py against src/sample.py's Decoder (itself checked against the reference by check_sample.py), on a
real checkpoint: four prompts of different lengths prefilled together (in two chunks), then single tokens, with rows
dropped in between. fp32 must agree to 1e-2 in the logits; bf16 (what the evaluations use) is reported.

  python3 scripts/check_fast_decode.py <checkpoint> <tokenizer.json>
"""
import json, sys, types
import torch
from src.config import Config
from src.sample import Decoder, Tokenizer
from src.fast_decode import FastDecoder

st = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False)
pre = json.loads(st["config"]); pre["adam_betas"] = tuple(pre["adam_betas"])
cfg = Config(**pre)
master = {k: v.cuda().float() for k, v in st["master"].items()}
bias = st["bias"].cuda().float()
tok = Tokenizer(json.load(open(sys.argv[2])))
qs = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
      "What is 7 * 8?",
      "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
      "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?"]
prompts = [tok.encode(f"<user>{q}<end_of_turn>\n" + (" think <assistant><think>" if j % 2 else "<assistant>")) for j, q in enumerate(qs)]
n_new = 6
ref, feed = [], []
for p in prompts:                                  # the reference, one prompt at a time; it feeds its own greedy tokens
    dec = Decoder(types.SimpleNamespace(master=master, bias=bias), cfg, 1, len(p) + n_new + 1)
    lg = [dec.step(torch.tensor([p], device="cuda"))[0]]
    f = []
    for i in range(n_new):
        f.append(int(lg[-1].argmax()))
        lg.append(dec.step(torch.tensor([[f[-1]]], device="cuda"))[0])
    ref.append(torch.stack(lg)); feed.append(f)
ok = True
for act in (torch.float32, torch.bfloat16):
    fd = FastDecoder(master, bias, cfg, len(prompts), max(map(len, prompts)) + n_new + 1, act=act)
    got = [[] for _ in prompts]
    lg = fd.prefill(prompts, chunk=2)
    rows = list(range(len(prompts)))
    for i in range(n_new + 1):
        for k, r in enumerate(rows):
            got[r].append(lg[k])
        if i == n_new:
            break
        if i == 3:                                 # drop row 2, reorder the rest
            rows = [3, 0, 1]
            fd.compact(torch.tensor([3, 0, 1], device="cuda"))
            lg = lg[[3, 0, 1]]
        lg = fd.step(torch.tensor([feed[r][i] for r in rows], device="cuda"))
    errs, agree, n = [], 0, 0
    for r in range(len(prompts)):
        g = torch.stack(got[r]); w = ref[r][:len(g)]
        errs.append(float((g - w).abs().max()))
        agree += int((g.argmax(-1) == w.argmax(-1)).sum()); n += len(g)
    name = "fp32" if act == torch.float32 else "bf16"
    print(f"{name}: logits max abs difference per prompt {', '.join(f'{e:.2e}' for e in errs)} (logits up to "
          f"{max(float(x.abs().max()) for x in ref):.1f}); same top token {agree}/{n}", flush=True)
    if act == torch.float32:
        ok &= max(errs) < 1e-2
    del fd
print("ok" if ok else "FAILED")
