"""Pack the metrics of every RL and evaluation run into run_logs/ (xz), without rollouts and adapters.

    python3 scripts/pack_run_logs.py OLIVIA_OUT_COPY [VPS_RESULTS=results] [OUT=run_logs]

OLIVIA_OUT_COPY: a copy of $WORK/rl_and_evals/out without rollouts_step*.jsonl and adapter*.pt. Rewrites only
run_logs/olivia/<run>/..., run_logs/vps/<run>/... (a file that is the same in both is kept under olivia/ only),
SHA256SUMS (of the files before compression), runs.json and RUNS.md; anything else in run_logs/ (birget/, README.md)
stays. Stops if a file holds a private string."""
import datetime, glob, hashlib, json, lzma, os, re, shutil, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLIVIA = sys.argv[1]
VPS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results")
DST = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "run_logs")
SKIP = re.compile(r"rollouts_step|adapter.*\.pt$|page\.html$")
PRIVATE = re.compile(r"/cluster/|/data/students|/Home/|/root/|ts\.net|[\w.+-]+@[\w-]+\.[a-z]{2,}|\b\d{1,3}(?:\.\d{1,3}){3}\b|\bgpu-\d+-\d+\b|modal\.com/apps/|wandb\.ai/")
START = "models/v0/sft/step_33208.pt"


def files(root):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if os.path.isfile(f) and not SKIP.search(f):
            out[os.path.relpath(f, root)] = f
    return out


def sha(b):
    return hashlib.sha256(b).hexdigest()


def summary(src, run, path, cfg):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    steps = [r for r in recs if r.get("kind") == "step"]
    evals = [r for r in recs if r.get("kind") == "eval"]
    row = dict(run=run, source=src, file=os.path.relpath(path, {"olivia": OLIVIA, "vps": VPS}[src]),
               date=datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat(), start_checkpoint=START,
               steps=len(steps), evals=len(evals))
    if cfg:
        row.update({k: cfg[k] for k in ("env", "lr", "passes", "prompts", "n", "rank") if k in cfg})
    if steps:
        first, last = steps[:4], steps[-4:]
        row.update(last_step=steps[-1]["step"], reward_first4=sum(r["reward"] for r in first) / len(first),
                   reward_last4=sum(r["reward"] for r in last) / len(last),
                   envs_last4={n: sum(r["envs"][n]["reward"] for r in last if n in r.get("envs", {})) / len(last) for n in steps[-1].get("envs", {})})
    if evals:
        e = evals[-1]
        row.update(eval_step=e["step"], eval_greedy=e.get("greedy"), eval_sampled=e.get("sampled"),
                   eval_envs={n: x.get("greedy") for n, x in e.get("envs", {}).items()})
    return row


for sub in ("olivia", "vps"):                                      # only these two and the index files are rewritten:
    if os.path.isdir(os.path.join(DST, sub)):                      # run_logs/birget/ and README.md are left alone
        shutil.rmtree(os.path.join(DST, sub))
os.makedirs(DST, exist_ok=True)
src = {"olivia": files(OLIVIA), "vps": files(VPS)}
sums, index, raw, packed, n = [], [], 0, 0, 0
for name in ("olivia", "vps"):
    for rel, path in src[name].items():
        b = open(path, "rb").read()
        if name == "vps" and rel in src["olivia"] and open(src["olivia"][rel], "rb").read() == b:
            continue
        hit = PRIVATE.search(b.decode("utf-8", "replace"))
        if hit:
            sys.exit(f"private string {hit.group(0)!r} in {name}/{rel}: not packed")
        out = os.path.join(DST, name, rel + ".xz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "wb").write(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))
        sums.append(f"{sha(b)}  {name}/{rel}")
        raw += len(b); packed += os.path.getsize(out); n += 1
        if rel.endswith(".jsonl") and os.path.basename(rel) == "log.jsonl":
            run = os.path.dirname(rel)
            c = os.path.join(os.path.dirname(path), "config.json")
            other = src["olivia" if name == "vps" else "vps"].get(os.path.join(run, "config.json"))
            cfg = json.load(open(c)) if os.path.exists(c) else json.load(open(other)) if other else None
            index.append(summary(name, run, path, cfg))
open(os.path.join(DST, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
index.sort(key=lambda r: (r["date"], r["run"], r["source"]))
json.dump(index, open(os.path.join(DST, "runs.json"), "w"), indent=1)
f3 = lambda v: "" if v is None else f"{v:.3f}"
with open(os.path.join(DST, "RUNS.md"), "w") as f:
    f.write("# RL and evaluation runs\n\nOne row per packed `log.jsonl`. Rewards are the mean over the first and the last 4 logged steps; "
            "the evaluation is the last one in the log (near-greedy, mean over the environments). `runs.json` has the same with the rewards per environment.\n\n"
            "| Date | Run | Copy | Environments | Steps | lr | Passes | Reward first 4 | Reward last 4 | Eval greedy |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|\n")
    for r in index:
        f.write(f"| {r['date']} | `{r['run']}` | {r['source']} | {r.get('env', '')} | {r['steps']} | {r.get('lr', '')} | {r.get('passes', '')} | "
                f"{f3(r.get('reward_first4'))} | {f3(r.get('reward_last4'))} | {f3(r.get('eval_greedy'))} |\n")
print(f"{n} files, {raw:,} bytes -> {packed:,} bytes packed; {len(index)} logs in the index")
