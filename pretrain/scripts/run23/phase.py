"""phase.py <ckpt_dir>: one job of a run made of phases (23 Dec 2026, the December run: main at 8k, then the cooldown at
32k, in one chain of 4-hour jobs). <ckpt_dir>/phases.json lists the phases in order:
    {"phases": [{"name": "main", "end": 37260, "argv": [...train.py arguments...], "env": {...}}, ...]}
The newest step_<n>.pt in <ckpt_dir> says where the run is; the first phase whose end lies beyond it runs
(scripts/train.py with its argv, which has --resume --ckpt_dir <ckpt_dir> --job_minutes). When a phase ends inside a
job and enough of the job's time is left, the next phase starts in the same job. Nothing left: "nothing to do".
Runs inside the container (scripts/run.sbatch -> scripts/run.sh)."""
import json, os, subprocess, sys, time

ck = sys.argv[1]
spec = json.load(open(os.path.join(ck, "phases.json")))
JOB_T0 = float(os.environ.get("JOB_T0") or time.time())
os.environ["JOB_T0"] = str(int(JOB_T0))


def newest():
    s = [int(f[5:-3]) for f in os.listdir(ck) if f.startswith("step_") and f.endswith(".pt") and f[5:-3].isdigit()]
    return max(s) if s else 0


while True:
    at = newest()
    todo = [p for p in spec["phases"] if p["end"] > at]
    if not todo:
        print(f"phase.py: nothing to do, the run is at step {at}", flush=True)
        sys.exit(0)
    p = todo[0]
    jm = next((float(p["argv"][i + 1]) for i, a in enumerate(p["argv"]) if a == "--job_minutes"), 0)
    left = jm - (time.time() - JOB_T0) / 60 if jm else 1e9
    if left < spec.get("min_minutes", 20):
        print(f"phase.py: {left:.0f} min left of this job: phase {p['name']} waits for the next job", flush=True)
        sys.exit(0)
    print(f"phase.py: step {at}, phase {p['name']} (to step {p['end']}), {left:.0f} min left", flush=True)
    env = dict(os.environ, **p.get("env", {}))
    r = subprocess.run([sys.executable, "scripts/train.py"] + p["argv"], env=env)
    if r.returncode:
        sys.exit(r.returncode)
    if newest() < p["end"]:          # stopped at the job's time limit (checkpoint written): the next job goes on
        sys.exit(0)
