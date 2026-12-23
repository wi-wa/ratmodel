"""Tokens per second of rl/sampler.py: P problems x n trajectories, reasoning + answer, up to --max_new tokens each.

  python3 scripts/bench.py --ckpt W.pt --tokenizer tokenizer.json --problems p.jsonl --n 1,2,4,8,16,32 --out DIR
"""
import argparse, json, os, re, time
import torch
from src.sample import Tokenizer
from rl.sampler import load_weights
from rl.sampler2 import Sampler2

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--tokenizer", required=True)
ap.add_argument("--problems", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", default="1,2,4,8,16,32"); ap.add_argument("--max_new", type=int, default=3072)
ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--shrink", type=float, default=0.75); ap.add_argument("--nprob", type=int, default=0); ap.add_argument("--slots", default="0", help="slots per setting of --n (0: all the rollouts at once), or one value"); ap.add_argument("--tag", default="")
ap.add_argument("--no_graph", action="store_true")
ap.add_argument("--timing", type=int, default=0, help="time the parts of this many steps at the full batch, then stop")
ap.add_argument("--save_text", type=int, default=1); ap.add_argument("--progress", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.perf_counter()
master, bias, cfg, _ = load_weights(a.ckpt)
print(f"weights {os.path.basename(a.ckpt)} in {time.perf_counter() - t0:.0f} s; d {cfg.d_model}, layers {cfg.n_layer}", flush=True)
tok = Tokenizer(json.load(open(a.tokenizer)))
stop = {tok.eos, tok.special["<end_of_turn>"]}
probs = [json.loads(l) for l in open(a.problems)]
if a.nprob:
    probs = probs[:a.nprob]
prompts = [tok.encode(f"<user>{p['question']}<end_of_turn>\n think <assistant><think>") for p in probs]
print(f"{len(prompts)} problems, prompt tokens {min(map(len, prompts))}-{max(map(len, prompts))}", flush=True)
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def answer(text):
    if "</think>" not in text:
        return None
    text = text.split("</think>", 1)[1]
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    for cand in (boxed[-1:] if boxed else []) + [text]:
        nums = NUM.findall(cand)
        if nums:
            try:
                return float(nums[-1].replace(",", ""))
            except ValueError:
                pass
    return None


s = Sampler2(master, bias, cfg, graph=not a.no_graph)
s.generate(prompts[:4], 2, 16, stop)                       # warm-up (kernel build, cuBLAS)
NS = [int(x) for x in a.n.split(",")]
_sl = [int(x) for x in a.slots.split(",")]
SL = {n: (_sl[i] if len(_sl) > 1 else _sl[0]) or None for i, n in enumerate(NS)}
for n in NS:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    if a.timing:
        s.start(prompts, n, 2 * a.timing + 16)
        s.tok.copy_(s.snap["logits"].argmax(-1).repeat_interleave(n))
        for _ in range(4):
            s.advance()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        for _ in range(a.timing):
            s.advance(); _ = s.tok.cpu(), s.lp.cpu()
        torch.cuda.synchronize(); plain = (time.perf_counter() - t1) / a.timing
        t1 = time.perf_counter()
        for _ in range(a.timing):
            s.graph.replay()
        torch.cuda.synchronize(); bare = (time.perf_counter() - t1) / a.timing
        us = s.used.float()
        print(f"   tiles in use per expert pass: mean {us[:, 0].mean():.0f}, most {int(us[:, 0].max())} of {s.T}; experts in use: mean {us[:, 1].mean():.0f}, most {int(us[:, 1].max())}")
        print(f"n={n} rows {s.B}: {1e3 * plain:.1f} ms per step with the tokens fetched = {s.B / plain:.0f} tokens/s at the full batch "
              f"(the recorded step alone {1e3 * bare:.1f} ms); tiles of {s.R} rows x {s.T}, budget mean {sum(s.Tb) / len(s.Tb):.0f}", flush=True)
        continue
    try:
        toks, lps, st = s.generate(prompts, n, a.max_new, stop, temp=a.temp, seed=a.seed, shrink=a.shrink, slots=SL[n], progress=a.progress)
    except torch.OutOfMemoryError as e:
        print(f"n={n}: out of memory ({str(e)[:120]})", flush=True)
        continue
    texts = [tok.decode(t) for t in toks]
    right = sum(1 for j, t in enumerate(texts) if (lambda p: p is not None and abs(p - probs[j // n]["gold"]) < 1e-6)(answer(t)))
    total = st["prefill_s"] + st["decode_s"]
    st.update(n=n, tokens_per_s=st["tokens"] / total, mean_tokens=st["tokens"] / st["rows"], correct=right,
              accuracy=right / st["rows"], mean_logprob=sum(map(sum, lps)) / st["tokens"], max_new=a.max_new, temp=a.temp)
    print(f"n={n}: {st['rows']} rollouts in {st['slots']} slots, {st['tokens']} tokens in {total:.1f} s (prefill {st['prefill_s']:.1f}, {st['steps']} steps) = "
          f"{st['tokens_per_s']:.0f} tokens/s; mean {st['mean_tokens']:.0f} tokens, {st['rows'] - st['ended']} cut at {a.max_new}; "
          f"correct {right}/{st['rows']}; mean logprob {st['mean_logprob']:.3f}; {st['compactions']} compactions; "
          f"peak {st['mem_gb']:.1f} GB", flush=True)
    with open(os.path.join(a.out, f"bench{a.tag}.jsonl"), "a") as f:
        f.write(json.dumps(st) + "\n")
    if a.save_text:
        with open(os.path.join(a.out, f"rollouts{a.tag}_n{n}.jsonl"), "w") as f:
            for j, t in enumerate(texts):
                f.write(json.dumps(dict(problem=j // n, gold=probs[j // n]["gold"], pred=answer(t), tokens=len(toks[j]),
                                        logprob=sum(lps[j]), text=t)) + "\n")
