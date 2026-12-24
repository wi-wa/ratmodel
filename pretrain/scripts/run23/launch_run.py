#!/usr/bin/env python3
"""launch_run.py: starts the December run on Olivia (23 Dec 2026, plans/run_dec23.md): the main phase at 8k and the
cooldown at 32k in one chain of 4-hour jobs (scripts/run23/phase.py picks the phase from the newest checkpoint).

  scripts/run23/launch_run.py --main_steps N --cool_steps M [--jobs 20] [--lr_factor 1.0] [--dry]

- The code is frozen at the commit given (--commit, the repository's HEAD by default): this folder's src/ scripts/ configs/
  are copied to Olivia pretrain/run23_code_<commit>, from which every job of the run starts (later edits here do not reach it).
- lr: the batch rule (rows of 4,096: lr=0.0026390 at batch_seqs 128 of 8,192 = 256 rows of 4,096) and the whole schedule
  (main + cooldown steps, steps_horizon -0.4); 100 warm-up steps, constant to 85% of the main steps, then linear to 0.1 of the
  peak at the end of the cooldown. --lr_factor scales it (0.7: the plan's fallback if the first 500 steps are unstable).
- Main: 128 rows of 8,192, fast20, --shard 2, micro-batch 4, RoPE 1e6, no document masking (fast20 cannot), MTP, wd 0.3,
  bias_rate 3e-3; checkpoints every ~790 steps (the newest 3 kept, and the main phase's last), evaluations and samples every
  ~1,570 steps. Cooldown: 32 rows of 32,768, the original path (fast20=0) with --shard 3, micro-batch 2, recompute_qkv,
  recompute_moe 14, document masking, from the main phase's last checkpoint (--data_start), evaluated at its start.
- Jobs: the first runs at once; the others are held (scontrol release them after the stability check of ~500 steps).
- The run is listed in results/live_runs.json with its own page (aviz run_dec23), results/<id>.phases.json for the page.
"""
import argparse, json, os, shlex, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from local_values import get, scrub

L = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(L, "results")
ap = argparse.ArgumentParser()
ap.add_argument("--main_steps", type=int, required=True)
ap.add_argument("--cool_steps", type=int, required=True)
ap.add_argument("--jobs", type=int, default=20)
ap.add_argument("--lr_factor", type=float, default=1.0)
ap.add_argument("--commit", default=None)
ap.add_argument("--tests_gpuh", type=float, default=0.0, help="GPU-hours of the tests before the run (for the page)")
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()

OL = get("PROJECT") + "/pretrain"
DATA = f"{OL}/data"
CKROOT = get("WORK") + "/pretrain-claude/ckpt"
commit = a.commit or subprocess.check_output(["git", "-C", L, "rev-parse", "HEAD"], text=True).strip()
dirty = subprocess.run(["git", "-C", L, "status", "--porcelain", "--", "src", "scripts", "configs"], capture_output=True, text=True).stdout.strip()
if dirty and not a.dry:
    sys.exit(f"src/ scripts/ configs/ have changes that are not committed:\n{dirty}")
CODE = f"{OL}/run23_code_{commit[:10]}"
rid = "m" + time.strftime("%m%d_%H%M%S")
CK = f"{CKROOT}/{rid}"
M, C = a.main_steps, a.cool_steps
TOT = M + C
DS = round(0.85 * M)
lr = 0.0026390 * a.lr_factor
common = ["n_layer=20", "kv_ratio=5", "kda_segments=-1", "rope_base=1000000", f"lr={lr:.7f}", "weight_decay=0.3", "mtp=1",
          "bias_rate=0.003", f"total_steps={TOT}", f"decay_start={DS}", "lr_floor=0.1", f"lr_steps={TOT}", "lr_rows=128"]
log = f"{OL}/claude/logs/{rid}.jsonl"
flags = ["--config", f"configs/{rid}.json", "--log", log, "--gpus", "4", "--ckpt_dir", CK, "--resume", "--job_minutes", "225",
         "--ckpt_keep", "3", "--ckpt_protect", str(M)]
main = (common + ["ctx=8192", "batch_seqs=128", "micro_seqs=4", "fast20=1"]
        + flags + ["--data", f"{DATA}/r23_main_t8192", "--shard", "2", "--stop_after", str(M), "--phase_continues",
                   "--eval_n", str(round(TOT / 1570)), "--sample_n", str(round(TOT / 1570)), "--ckpt_n", str(round(TOT / 790))])
cool = (common + ["ctx=32768", "batch_seqs=32", "micro_seqs=2", "fast20=0", "recompute_qkv=1", "recompute_moe=14", "doc_mask=1"]
        + flags + ["--data", f"{DATA}/r23_cool_t32768", "--shard", "3", "--data_start", str(M), "--eval_at_start",
                   "--eval_n", str(max(1, round(C / 1570))), "--sample_n", str(max(1, round(C / 1570))), "--ckpt_n", str(max(1, round(C / 790))),
                   "--out", f"{OL}/claude/logs/{rid}.json"])
env = {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}
phases = dict(run=rid, commit=commit, code=CODE, min_minutes=20,
              phases=[dict(name="main", end=M, argv=main, env=env), dict(name="cooldown", end=TOT, argv=cool, env=env)])
tok_main, tok_step = 128 * 8192, 128 * 8192
page_meta = dict(title="December run: 20 layers, main 8k -> cooldown 32k -> SFT", commit=commit,
                 phases=[dict(name="main", start=0, end=M, sec_per_step=tok_step / 228e3, overhead=0.07),
                         dict(name="cooldown", start=M, end=TOT, sec_per_step=tok_step / 132e3, overhead=0.06)],
                 planned=[dict(name="SFT", start=TOT, end=TOT + 1720)],
                 budget=dict(total=288, tests=15, main=203, cooldown=52, SFT=18),
                 notes=[f"main: {M:,} steps of 128 rows of 8,192 (r23_main_t8192: articles x3, raw x4, code/maths x2, Kimi x2, agentic x2), "
                        f"fast20, no document masking (fast20 cannot), RoPE 1e6",
                        f"cooldown: {C:,} steps of 32 rows of 32,768 (r23_cool_t32768), document masking",
                        f"lr: peak {lr * (TOT / 5200) ** -0.4 * (128 / 64) ** 0.4:.3g} after 100 warm-up steps, constant to step {DS:,}, "
                        f"then linear to 0.1 of the peak at step {TOT:,}; SFT (not started, waits for the user) 0.1 -> 0.01",
                        "evaluations and samples every ~1,570 steps, checkpoints every ~790 (newest 3 kept + the main phase's end)"])
print(json.dumps(dict(run=rid, code=CODE, ckpt=CK, main=" ".join(main), cool=" ".join(cool)), indent=1))
if a.dry:
    sys.exit(0)


def sh(cmd):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "olivia", cmd], capture_output=True, text=True, timeout=300)
    if r.returncode:
        sys.exit(f"olivia: {cmd[:200]}: {r.stderr[-500:]}")
    return r.stdout


subprocess.run(["rsync", "-a", "--delete", "--exclude", "__pycache__", "-e", "ssh -o BatchMode=yes",
                *[os.path.join(L, d) for d in ("src", "scripts", "configs")], f"olivia:{CODE}/"], check=True)
sh(f"test ! -e {CK} && mkdir -p {CODE}/logs {CK} {OL}/claude/logs && touch {CK}/.rotate_ok && cp {CODE}/configs/main.json {CODE}/configs/{rid}.json && "
   f"test -f {DATA}/r23_main_t8192/train_repeats.npy -a -f {DATA}/r23_cool_t32768/stats.json")
json.dump(json.load(open(os.path.join(L, "configs", "main.json"))), open(os.path.join(RES, f"{rid}.config.json"), "w"), indent=2)
tmp = os.path.join(RES, f".{rid}.phases.json")
json.dump(phases, open(tmp, "w"), indent=1)
subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", tmp, f"olivia:{CK}/phases.json"], check=True)
os.remove(tmp)
json.dump(page_meta, open(os.path.join(RES, f"{rid}.phases.json"), "w"), indent=1)
jobs = []
for i in range(a.jobs):
    out = sh(f"cd {CODE} && sbatch --account={get('ACCOUNT')} --parsable --job-name={rid} --dependency=singleton {'--hold ' if i else ''}--nodes=1 --gpus=4 --gpus-per-node=4 "
             f"--cpus-per-task=64 --mem=640G --time=04:00:00 --output={OL}/claude/logs/slurm-%j.out scripts/run.sbatch "
             f"python3 scripts/run23/phase.py {CK}")
    jobs.append(out.strip().splitlines()[-1])
print("jobs:", ",".join(jobs))
MAN = os.path.join(RES, "live_runs.json")
sys.path.insert(0, L)
from src.config import from_file
cfg_json = json.loads(from_file(json.load(open(os.path.join(L, "configs", "main.json"))), [o for o in main if "=" in o and not o.startswith("--")])[0].to_json())
import fcntl
with open(os.path.join(RES, ".live_runs.lock"), "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    man = json.load(open(MAN))
    used = {m.get("slot", 0) for m in man}
    man.append(json.loads(scrub(json.dumps(dict(id=rid, name="December run: 20L main 8k (39B tokens) -> cooldown 32k", job=",".join(jobs), log=rid,
                    slot=next((s for s in range(1, 9) if s not in used), 0), lr=lr, config=f"results/{rid}.config.json",
                    overrides=main, cool_overrides=cool, data={"train": "r23_main_t8192/train_tokens.bin", "val": "r23_main_t8192/val_tokens.bin"},
                    where="olivia", gpus=4, submitted=int(time.time()), commit=commit, code=CODE, ckpt=CK,
                    page="run_dec23", page_title="December run (20 layers)", tests_gpuh=a.tests_gpuh, cfg=cfg_json)))))   # (paths as placeholders: the list is tracked)
    open(MAN + ".tmp", "w").write("[\n" + ",\n".join(" " + json.dumps(m) for m in man) + "\n]\n")
    os.replace(MAN + ".tmp", MAN)
print(f"run {rid}: first job {jobs[0]} queued, {len(jobs) - 1} held (scontrol release {','.join(jobs[1:])} after the stability check)")
