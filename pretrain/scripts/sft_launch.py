# HISTORICAL (marked 24 Dec 2026): this script started the first run's SFT, m1209_073133 (9 Dec 2026; finished). It expects the hard link step_31308.pt in
# m1209_073133's checkpoint folder, which is gone. The December run's phases are started by scripts/run23/launch_run.py.
"""Start the SFT run of the plan of 8 Dec 2026 (README "SFT after the cooldown") on Olivia, 4 GH200: scripts/train.py on
data/sft_v1_t32768 (scripts/sft_build.py; the loss only on its trained tokens) from the cooldown m1208_161822's final
checkpoint step_31308.pt with its optimizer state, 1,900 steps of 16 rows of 32,768 (= one pass, 0.996B tokens, 0.477B
trained), steps 31,308 -> 33,208.
lr: the cooldown's line continued: 2.64e-4 (20% of the peak 1.32e-3) at step 31,308 falling linearly to 1.3e-5 (1%) at
33,208, no warm-up (the optimizer state is carried): decay_start 23,308 = 33,208 - 9,900, lr_floor 0.01.
Everything else as the cooldown: doc_mask, rope_base 1e6, MTP, wd 0.3, bias_rate 0.003; eval_n 8, sample_n 8, ckpt_n 4,
a checkpoint at every job's end and at the end (step_33208.pt). Two 4-hour jobs in a singleton chain (the run needs about
2.6 hours: the second exits with "nothing to do" and can be cancelled).

  python3 scripts/sft_launch.py            what it would do
  python3 scripts/sft_launch.py --go       do it (only when the user says so)
"""
import json, os, shlex, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_values import get

GO = "--go" in sys.argv
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, S0, E = "m1208_161822", 31308, 33208
OL = get("PROJECT") + "/pretrain"
CK = get("WORK") + "/pretrain-claude/ckpt"
DATA = f"{OL}/data/sft_v1_t32768"
rid = "m" + time.strftime("%m%d_%H%M%S")
cfg_args = (f"ctx=32768 batch_seqs=16 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps={E} decay_start={E - 9900} "
            f"lr_floor=0.01 lr_steps=29400 lr_rows=64 doc_mask=1 rope_base=1000000")
cmd = (f"python3 scripts/train.py --config results/{rid}.config.json --log logs/{rid}.jsonl --out logs/{rid}.json {cfg_args} "
       f"--gpus 4 --eval_n 8 --ckpt_n 4 --sample_n 8 --data {DATA} --ckpt_dir {CK}/{rid} --resume --data_start {S0} "
       f"--eval_at_start --job_minutes 225")
sb = (f"sbatch --account={get('ACCOUNT')} --parsable --job-name={rid} --dependency=singleton --nodes=1 --gpus=4 --gpus-per-node=4 --cpus-per-task=64 "
      f"--mem=640G --time=04:00:00 scripts/run.sbatch {cmd}")


def sh(c, **kw):
    print("+", c if isinstance(c, str) else " ".join(c), flush=True)
    return subprocess.run(c, shell=isinstance(c, str), check=True, text=True, capture_output=True, **kw).stdout


ck = f"{CK}/{SRC}/step_{S0}.pt"
print(f"run {rid}: from {ck}\n  {cmd}\n  two jobs: {sb}")
if not GO:
    sys.exit("(dry: nothing done; --go starts it)")
sh(f"ssh olivia 'test -f {ck} && ! squeue -h -n {SRC} | grep -q RUNNING'")       # the cooldown has ended
# the config copy, the log so far (the cooldown's records up to its last step, without its end records), the checkpoint
json.dump(json.load(open(f"{L}/results/{SRC}.config.json")), open(f"{L}/results/{rid}.config.json", "w"), indent=2)
head = f"{L}/results/.{rid}.head.jsonl"
with open(f"{L}/results/{SRC}.jsonl") as f, open(head, "w") as g:
    for line in f:
        r = json.loads(line)
        if "final" in r or "summary" in r:
            break
        if "eval" in r and r["eval"]["step"] >= S0:                 # (the SFT run's start eval is at that step)
            continue
        g.write(line)
sh(["python3", f"{L}/scripts/places.py", "sync", "olivia"], cwd=L)
sh(f"ssh olivia 'mkdir -p {CK}/{rid} && ln {ck} {CK}/{rid}/'")
sh(["rsync", "-a", f"{L}/results/{rid}.config.json", f"olivia:{OL}/claude/results/"])
sh(["rsync", "-a", head, f"olivia:{OL}/claude/logs/{rid}.jsonl"])
os.remove(head)
jobs = [sh(f"ssh olivia {shlex.quote(f'cd {OL}/claude && {sb}')}").strip().splitlines()[-1] for _ in range(2)]
import fcntl
with open(f"{L}/results/.live_runs.lock", "w") as lock:              # (as launch.py: the lock, a free colour, the format)
    fcntl.flock(lock, fcntl.LOCK_EX)
    runs = json.load(open(f"{L}/results/live_runs.json"))
    prev = next(m for m in runs if m["id"] == SRC)
    try:
        rows = json.load(open(f"{L}/page/rows.json"))
    except (OSError, ValueError):
        rows = {}
    gone, picked = rows.get("deleted", {}), rows.get("hl", {})
    used = {picked.get(m["id"], m.get("slot", 0)) for m in runs if m["id"] not in gone}
    ov = [o for o in prev["overrides"] if not o.startswith(("total_steps=", "decay_start=", "lr_floor=", "data=", "resume="))]
    ov += [f"total_steps={E}", f"decay_start={E - 9900}", "lr_floor=0.01", "data=sft_v1_t32768", f"resume={SRC}@{S0}"]
    entry = dict(prev, id=rid, log=rid, job=",".join(jobs), config=f"results/{rid}.config.json", overrides=ov,
                 slot=next((s for s in range(1, 9) if s not in used), 0), submitted=int(time.time()),
                 name=f"v3 SFT: agentic (successful, assistant turns only) + replay, 32k, lr 20% -> 1% (from {SRC} @{S0})",
                 data=dict(train="sft_v1_t32768/train_tokens.bin", val="sft_v1_t32768/val_tokens.bin"),
                 note=f"SFT of the cooldown from step {S0} (--data_start {S0} --eval_at_start), 4 h jobs (singleton chain, --resume --job_minutes 225)",
                 cfg=dict(prev["cfg"], total_steps=E, decay_start=E - 9900, lr_floor=0.01))
    runs.append(entry)
    tmp = f"{L}/results/live_runs.json.tmp"
    open(tmp, "w").write("[\n" + ",\n".join(" " + json.dumps(m) for m in runs) + "\n]\n")
    os.replace(tmp, f"{L}/results/live_runs.json")
print(f"started {rid}: jobs {', '.join(jobs)}; added to results/live_runs.json")
