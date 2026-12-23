"""Completions of a pretraining checkpoint to a run's visualization samples, with the run's own sampler (src/sample.py:
greedy and sampled, the same noise seeds as the samples written during the run, so they are comparable step by step).
Appends one record {"sample": {step, out, ...}} per checkpoint to --out (JSON lines, like the run's log).

  python3 scripts/ckpt_samples.py --ckpt ckpt/<run>/step_2940.pt --config results/<run>.config.json \
      --tokenizer data/<corpus>/tokenizer.json --out samples.jsonl
"""
import argparse, json, time
import torch
from src.config import N_SAMPLES, Config
from src.fast_model import FastModel
from src import sample as S

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", action="append", default=[], help="checkpoint(s), in order")
ap.add_argument("--ckpt_dir", default=None, help="also every step_<n>.pt in this folder whose step is not in --out yet")
ap.add_argument("--config", required=True, help="the run's config copy: its visualization_sample<i> are the prompts")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
run = json.load(open(args.config))
run = run.get("run", run)
prompts = [run.get(f"visualization_sample{i}", "") for i in range(1, N_SAMPLES + 1)]
spec = json.load(open(args.tokenizer))
if args.ckpt_dir:
    import os
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["sample"]["step"] for l in open(args.out) if l.strip()}
    saved = sorted((int(f[5:-3]), f) for f in os.listdir(args.ckpt_dir) if f.startswith("step_") and f.endswith(".pt") and f[5:-3].isdigit())
    args.ckpt += [os.path.join(args.ckpt_dir, f) for n, f in saved if n not in done]
    print("checkpoints to sample:", args.ckpt, flush=True)
for path in args.ckpt:
    t0 = time.perf_counter()
    st = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    pre = json.loads(st["config"]); pre["adam_betas"] = tuple(pre["adam_betas"])
    cfg = Config(**pre)
    model = FastModel(cfg, device="cuda", seed=0)
    for k, v in st["master"].items():
        model.master[k].copy_(v)
    model.bias.copy_(st["bias"])
    model.refresh_derived()
    step = st["step"]
    del st
    sampler = S.Sampler(spec, prompts, cfg)
    ts = time.perf_counter()
    with torch.no_grad():
        out = sampler.run(model, cfg)
    rec = dict(sample=dict(step=step, ckpt=path, seconds=time.perf_counter() - ts, numbers=sampler.numbers,
                           prompts=sampler.prompts, out=out))
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"step {step}: {time.perf_counter() - t0:.0f} s", flush=True)
    for i, o in zip(sampler.numbers, out):
        print(f"  [{i}] greedy:  {o['greedy']!r}\n      sampled: {o['sampled']!r}", flush=True)
    del model
    torch.cuda.empty_cache()
