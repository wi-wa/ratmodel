"""GSM8K (test, the first --n problems) with and without reasoning, sampled (temperature --temp), by src/fast_decode.py.

  python3 scripts/gsm8k_eval.py --ckpts a.pt[,b.pt,...] --name NAME --tokenizer tokenizer.json --gsm8k test.parquet --out DIR

Several checkpoints are averaged (master weights and router selection bias). The prompt is the question as the user
turn in mwdf's chat template: "<user>Q<end_of_turn>\\n<assistant>" (no reasoning) or "<user>Q<end_of_turn>\\n think
<assistant><think>" (reasoning). A completion ends at <end_of_turn> or end-of-text, or after --max_new tokens. The
answer: the last number of the reply (after </think>; a \\boxed{} one first); with reasoning and no </think>, none.
Writes DIR/NAME_{plain,think}.jsonl (every completion) and appends a line per mode to DIR/summary.jsonl.
"""
import argparse, json, math, os, re, time
import torch
import pyarrow.parquet as pq

from src.config import Config
from src.sample import Tokenizer
from src.fast_decode import FastDecoder

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--gsm8k", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--max_new", type=int, default=2048)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--modes", default="plain,think")
ap.add_argument("--act", default="fp32", help="activations: fp32 (the reference maths) or bf16")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

t0 = time.perf_counter()
paths = args.ckpts.split(",")
master, bias, cfg = None, None, None
for p in paths:
    st = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    if cfg is None:
        pre = json.loads(st["config"]); pre["adam_betas"] = tuple(pre["adam_betas"])
        cfg = Config(**pre)
        master = {k: v.cuda().float() for k, v in st["master"].items()}
        bias = st["bias"].cuda().float()
    else:
        for k, v in st["master"].items():
            master[k] += v.cuda().float()
        bias += st["bias"].cuda().float()
    del st
if len(paths) > 1:
    for v in master.values():
        v /= len(paths)
    bias /= len(paths)
print(f"weights: {' + '.join(os.path.basename(p) for p in paths)} ({time.perf_counter() - t0:.0f} s)", flush=True)

tok = Tokenizer(json.load(open(args.tokenizer)))
EOS, EOT = tok.eos, tok.special["<end_of_turn>"]
tab = pq.read_table(args.gsm8k)
Q = tab.column("question").to_pylist()[:args.n]
A = [a.split("####")[-1].strip().replace(",", "") for a in tab.column("answer").to_pylist()[:args.n]]
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def answer(text, think):
    if think:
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


for mode in args.modes.split(","):
    think = mode == "think"
    ts = time.perf_counter()
    prompts = [tok.encode(f"<user>{q}<end_of_turn>\n" + (" think <assistant><think>" if think else "<assistant>")) for q in Q]
    dec = FastDecoder(master, bias, cfg, len(prompts), max(map(len, prompts)) + args.max_new + 1,
                      act=torch.float32 if args.act == "fp32" else torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    logits = dec.prefill(prompts)
    rows = list(range(len(prompts)))                    # the question of each row of the decoder
    out = [[] for _ in prompts]
    ended = [False] * len(prompts)
    steps = 0
    for i in range(args.max_new):
        probs = torch.softmax(logits / args.temp, -1)
        nxt = torch.multinomial(probs, 1, generator=gen)[:, 0]
        nl = nxt.tolist()
        live = []
        for k, (r, t) in enumerate(zip(rows, nl)):
            if t in (EOS, EOT):
                ended[r] = True
            else:
                out[r].append(t)
                live.append(k)
        steps += 1
        if not live or i == args.max_new - 1:
            break
        if len(live) < len(rows):                         # finished rows leave the batch
            keep = torch.tensor(live, device="cuda")
            dec.compact(keep)
            rows = [rows[k] for k in live]
            nxt = nxt[keep]
        logits = dec.step(nxt)
        if i == 0:
            torch.cuda.synchronize(); t1 = time.perf_counter()
        if i == 64:
            torch.cuda.synchronize(); print(f"  {mode}: prefill+first token {t1 - ts:.1f} s, {1e3 * (time.perf_counter() - t1) / 64:.0f} ms per step at {dec.B} rows", flush=True)
        if (i + 1) % 256 == 0:
            print(f"  {mode}: {i + 1} tokens, {sum(not e for e in ended)} rows going, {time.perf_counter() - ts:.0f} s", flush=True)
    del dec
    torch.cuda.empty_cache()
    recs, right = [], 0
    for j, q in enumerate(Q):
        text = tok.decode(out[j])
        pred = answer(text, think)
        ok = pred is not None and abs(pred - float(A[j])) < 1e-6
        right += ok
        recs.append(dict(i=j, question=q, gold=A[j], pred=pred, correct=bool(ok), ended=ended[j], tokens=len(out[j]), text=text))
    with open(os.path.join(args.out, f"{args.name}_{mode}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    n = len(Q)
    acc = right / n
    summ = dict(name=args.name, ckpts=[os.path.basename(p) for p in paths], mode=mode, n=n, correct=right, accuracy=acc,
                stderr=math.sqrt(acc * (1 - acc) / n), temp=args.temp, max_new=args.max_new,
                cut=sum(not r["ended"] for r in recs), no_answer=sum(r["pred"] is None for r in recs),
                mean_tokens=sum(r["tokens"] for r in recs) / n, seconds=time.perf_counter() - ts)
    with open(os.path.join(args.out, "summary.jsonl"), "a") as f:
        f.write(json.dumps(summ) + "\n")
    print(f"{args.name} {mode}: {right}/{n} = {acc:.1%} (+-{summ['stderr']:.1%}); cut at {args.max_new}: {summ['cut']}, "
          f"no answer: {summ['no_answer']}, mean {summ['mean_tokens']:.0f} tokens; {summ['seconds']:.0f} s", flush=True)
