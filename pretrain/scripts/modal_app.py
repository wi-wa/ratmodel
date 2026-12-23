"""A training run on Modal: one container with several H200 (scripts/launch.py on=modal starts it, from birget's copy
of the code, where the Modal login is; see the README).

  modal run --detach scripts/modal_app.py --run-id m1125_220000 --corpus mix_v1_tok32k --train-args "--config results/m1125_220000.config.json ..."

The container has the same software as the Olivia jobs (the same container tag, for x86). The corpus comes from the
volume moe-pretrain-data (uploaded from birget); the run writes to the volume moe-pretrain-runs, folder <run id>:
<run id>.jsonl (the step log), stdout.log, status.json, ckpt/ (checkpoints). The volume is committed every 30 s, so
the tracker on the VPS can read the log while the run goes on.
MOE_GPU (when starting) picks the GPUs, default "H200:4".

--resume-from <run id>@<step>: the run starts from that run's checkpoint after <step> steps (a copy of it becomes this
run's first checkpoint) and its log starts with that run's log up to there, so the row on the page shows the whole
history; the run's clock goes on from that point.
"""
import json, os, shutil, subprocess, sys, threading, time
import modal

GPU = os.environ.get("MOE_GPU", "H200:4")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE, DATA, RUNS = "/root/moe", "/data", "/runs"
app = modal.App("moe-pretrain")
image = (modal.Image.from_registry("lmsysorg/sglang:v0.5.10.post1").entrypoint([])
         .add_local_dir(HERE, CODE, copy=False, ignore=["**/__pycache__", "logs"]))
data_vol = modal.Volume.from_name("moe-pretrain-data")
runs_vol = modal.Volume.from_name("moe-pretrain-runs")


@app.function(image=image, gpu=GPU, cpu=32, memory=262144, timeout=8 * 3600, volumes={DATA: data_vol, RUNS: runs_vol})
def train(run_id: str, train_args: str, corpus: str, resume_from: str = ""):
    out = os.path.join(RUNS, run_id)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log_path, clock = os.path.join(out, run_id + ".jsonl"), 0.0
    if resume_from:
        src, _, n = resume_from.partition("@")
        os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
        if not os.listdir(os.path.join(out, "ckpt")):        # the first start of this run
            shutil.copyfile(os.path.join(RUNS, src, "ckpt", f"step_{n}.pt"), os.path.join(out, "ckpt", f"step_{n}.pt.tmp"))
            os.replace(os.path.join(out, "ckpt", f"step_{n}.pt.tmp"), os.path.join(out, "ckpt", f"step_{n}.pt"))
            with open(os.path.join(RUNS, src, src + ".jsonl")) as old, open(log_path + ".tmp", "w") as new:
                for line in old:                             # that run's records before step <n> (steps count from 0)
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if "final" in r or ("bpb" in r and r["step"] >= int(n)):
                        break
                    new.write(line)
                    if "bpb" in r:
                        clock = r["t"]
            os.replace(log_path + ".tmp", log_path)
            print(f"starting from {src} after {n} steps: checkpoint and log copied in {time.time() - t0:.0f} s, "
                  f"the clock goes on from {clock:.0f} s", flush=True)
    # a start after the first (Modal takes containers away and starts the call again): on from the newest checkpoint,
    # and the clock from the last step before it
    saved = [int(f[5:-3]) for f in (os.listdir(os.path.join(out, "ckpt")) if os.path.isdir(os.path.join(out, "ckpt")) else [])
             if f.startswith("step_") and f.endswith(".pt") and f[5:-3].isdigit()]
    if saved and not clock and os.path.exists(log_path):
        for line in open(log_path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "bpb" in r and r["step"] < max(saved):
                clock = max(clock, r["t"])
    train_args += " --resume"            # (without a checkpoint this starts at step 0)

    def status(state, **more):
        with open(os.path.join(out, "status.json.tmp"), "w") as fh:
            json.dump(dict(state=state, time=time.time(), started=t0, **more), fh)
        os.replace(os.path.join(out, "status.json.tmp"), os.path.join(out, "status.json"))

    status("starting")
    runs_vol.commit()
    local = os.path.join("/tmp", corpus)                 # the corpus on the container's own disk: every process reads it
    if not os.path.isdir(local):
        shutil.copytree(os.path.join(DATA, corpus), local)
    print(f"corpus copied in {time.time() - t0:.0f} s", flush=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout, flush=True)
    print(subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout[:1200], flush=True)
    cmd = (f"scripts/run.sh python3 scripts/train.py {train_args} --data {local} --log {log_path} --out {out}/{run_id}.json "
           f"--ckpt_dir {out}/ckpt")
    print(cmd, flush=True)
    proc = subprocess.Popen(cmd, shell=True, cwd=CODE, env=dict(os.environ, JOB_T0=str(int(time.time() - clock))),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def pump():
        with open(os.path.join(out, "stdout.log"), "a") as fh:
            for line in proc.stdout:
                fh.write(line); fh.flush()
                print(line, end="", flush=True)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    while proc.poll() is None:
        time.sleep(30)
        status("running")
        runs_vol.commit()
    th.join(timeout=30)
    status("finished" if proc.returncode == 0 else "failed", returncode=proc.returncode, seconds=time.time() - t0)
    runs_vol.commit()
    if proc.returncode:
        raise RuntimeError(f"training ended with code {proc.returncode}")


@app.local_entrypoint()
def main(run_id: str, train_args: str, corpus: str, resume_from: str = "", wait: bool = False):
    call = train.spawn(run_id, train_args, corpus, resume_from)
    print("call", call.object_id, flush=True)
    if wait:
        call.get()
