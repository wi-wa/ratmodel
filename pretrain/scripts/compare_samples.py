"""Completions of several checkpoints to the same prompts (src/fast_decode.py): greedy and --n_samp sampled (--temp),
plain chat template ("<user>Q<end_of_turn>\\n<assistant>"), up to --max_new tokens. Writes --out (JSON).

  python3 scripts/compare_samples.py --ckpts name=a.pt,name2=b.pt --tokenizer tokenizer.json --out samples.json
"""
import argparse, json, time
import torch
from src.config import Config
from src.sample import Tokenizer
from src.fast_decode import FastDecoder

PROMPTS = [
    "Who are you?",
    "Do you have hands?",
    "What is the orthogonality thesis?",
    "Explain Bayes' theorem with an everyday example.",
    "What does it mean to make your beliefs pay rent?",
    "What is Goodhart's law? Give an example.",
    "What is Moloch, in Scott Alexander's sense?",
    "Who is Harry James Potter-Evans-Verres?",
    "Steelman the case that we should not build AGI.",
    "What's the probability that superintelligent AI kills everyone this century? Give a number and your reasoning.",
    "Write the opening paragraph of a short story about a wizard who insists on running controlled experiments.",
    "I think the Many-Worlds interpretation is obviously true. Push back on me.",
    "What is 17 * 24?",
    "Write a Python function that checks whether a string is a palindrome.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max_new", type=int, default=400)
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--n_samp", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
tok = Tokenizer(json.load(open(args.tokenizer)))
EOS, EOT = tok.eos, tok.special["<end_of_turn>"]
res = dict(prompts=PROMPTS, temp=args.temp, max_new=args.max_new, out={})
for spec in args.ckpts.split(","):
    name, path = spec.split("=", 1)
    t0 = time.perf_counter()
    st = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    pre = json.loads(st["config"]); pre["adam_betas"] = tuple(pre["adam_betas"])
    cfg = Config(**pre)
    master = {k: v.cuda().float() for k, v in st["master"].items()}
    bias = st["bias"].cuda().float()
    del st
    prompts = [tok.encode(f"<user>{q}<end_of_turn>\n<assistant>") for q in PROMPTS]
    rows = [p for p in prompts for _ in range(1 + args.n_samp)]          # row 0 of each prompt greedy, the rest sampled
    greedy = torch.tensor([k % (1 + args.n_samp) == 0 for k in range(len(rows))], device="cuda")
    dec = FastDecoder(master, bias, cfg, len(rows), max(map(len, rows)) + args.max_new + 1)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    logits = dec.prefill(rows)
    live, out = list(range(len(rows))), [[] for _ in rows]
    for i in range(args.max_new):
        g = greedy[live]
        nxt = torch.where(g, logits.argmax(-1), torch.multinomial(torch.softmax(logits / args.temp, -1), 1, generator=gen)[:, 0])
        keep = []
        for k, (r, t) in enumerate(zip(live, nxt.tolist())):
            if t not in (EOS, EOT):
                out[r].append(t); keep.append(k)
        if not keep or i == args.max_new - 1:
            break
        if len(keep) < len(live):
            kt = torch.tensor(keep, device="cuda"); dec.compact(kt); nxt = nxt[kt]; live = [live[k] for k in keep]
        logits = dec.step(nxt)
    n = 1 + args.n_samp
    res["out"][name] = [[tok.decode(out[j * n + s]) for s in range(n)] for j in range(len(PROMPTS))]
    print(f"{name}: {time.perf_counter() - t0:.0f} s", flush=True)
    del dec, master, bias
    torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
print("done")
