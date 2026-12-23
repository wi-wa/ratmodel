"""RL on Modal: the same code as on birget and Olivia in a Modal container with one GPU (default H200).

  modal run scripts/modal_rl.py::probe                        the sandboxes (bubblewrap) and the task self-test, no GPU
  modal run --detach scripts/modal_rl.py::train --name RUN [--extra "--passes 2"]
                                                              scripts/rl_train.py --out /rlvol/out/RUN --resume <extra>
  RL_GPU=H100 modal run ...                                   another GPU type

Volume `ratmodel-rl` (mounted at /rlvol): ckpt/step_33208.pt, tokenizer.json, data/ (math_train, math500, lwbench),
out/RUN/ (log.jsonl, rollouts, adapter, train.log), cache/ (the compiled kernels). The code (rl, scripts, src,
master_config.json) is copied into the image at launch, so a run has the code and the config of the moment it started.
The volume is committed every minute while a run goes, so `modal volume get` (scripts/rl_publish.sh RUN modal) sees
the log. A run that Modal interrupts starts again and resumes from its last step.
"""
import os, shlex, subprocess, sys, threading
import modal

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.environ.get("RL_GPU", "H200")
app = modal.App("ratmodel-rl")
vol = modal.Volume.from_name("ratmodel-rl", create_if_missing=True)
# The container of pretraining and of Olivia (torch 2.9.1, flash-attn-4, quack-kernels, nvcc), plus bubblewrap and the
# shell tools of the sandboxes.
image = (modal.Image.from_registry("lmsysorg/sglang:v0.5.10.post1").entrypoint([])
         .apt_install("bubblewrap", "coreutils", "findutils", "grep", "sed", "gawk", "tar", "gzip", "bzip2", "xz-utils", "diffutils",
                      "file", "xxd", "bc", "jq", "less", "procps", "util-linux", "zip", "unzip", "bsdmainutils", "patch")
         .env(dict(PYTHONPATH="/code", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
                   QUACK_CACHE_DIR="/tmp/quack", QUACK_CACHE_ENABLED="0",
                   RL_CKPT="/rlvol/ckpt/step_33208.pt", RL_TOKENIZER="/rlvol/tokenizer.json", RL_SHELL_NPROC="1000000")))
for d in [d for d in ("rl", "scripts", "src", "prompts", "prompts_boxed") if os.path.isdir(os.path.join(HERE, d))]:
    image = image.add_local_dir(os.path.join(HERE, d), f"/code/{d}", ignore=["**/__pycache__/**", "**/*.pyc"])
image = image.add_local_file(os.path.join(HERE, "master_config.json"), "/code/master_config.json")


def run(cmd, log=None):
    """The command in /code, its output to ours and to the file log."""
    env = dict(os.environ, XDG_CACHE_HOME="/rlvol/cache" if os.path.isdir("/rlvol") else "/tmp/cache")   # (not in the image's
    p = subprocess.Popen(cmd, cwd="/code", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)   # env: the mount point must stay empty)
    f = open(log, "a") if log else None
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        if f:
            f.write(line); f.flush()
    return p.wait()


@app.function(image=image, cpu=8, memory=32768, timeout=1800)
def probe(n: int = 2):
    """Do the sandboxes work in a Modal container (gVisor)? bwrap itself, python3 with sympy inside one, the task self-test."""
    print(subprocess.run("bwrap --version; bwrap --unshare-all --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp bash -c 'echo in-sandbox uid $(id -u); ls /proc | head -3'",
                         shell=True, capture_output=True, text=True), flush=True)
    code = ("from rl.shell import ShellPool\nimport time\np = ShellPool(timeout=30.0, warm=8)\n"
            "i = p.submit(1, \"python3 -c 'import sympy, numpy; print(sympy.__version__, numpy.__version__, sympy.factorint(360))'; pwd; id -u; nproc\")\n"
            "p.close(1)\nt = time.time(); got = {}\nwhile i not in got and time.time() - t < 60: got.update(p.poll(wait=0.1))\nprint(got)\n")
    run(["python3", "-c", code])
    return run(["python3", "scripts/tasks_test.py", str(n)])


@app.function(image=image, gpu=GPU, cpu=16, memory=98304, volumes={"/rlvol": vol}, timeout=86400,
              retries=modal.Retries(max_retries=10, initial_delay=10.0, backoff_coefficient=1.0))
def train(name: str, extra: str = "", script: str = "scripts/rl_train.py"):
    out = f"/rlvol/out/{name}"
    os.makedirs(out, exist_ok=True); os.makedirs("/rlvol/cache", exist_ok=True)
    stop = threading.Event()

    def commits():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:                                 # (a failed commit must not end the run)
                print("volume commit failed:", e, flush=True)
    threading.Thread(target=commits, daemon=True).start()
    print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout, flush=True)
    rc = run(["python3", script, "--data", "/rlvol/data", "--out", out, "--resume"] + shlex.split(extra), log=f"{out}/train.log")
    stop.set()
    vol.commit()
    if rc:
        raise RuntimeError(f"{script} ended with code {rc}")
    return rc


@app.function(image=image, cpu=16, memory=32768, timeout=1800)
def stress(n: int = 3000, warm: int = 1024, debug: int = 1, nproc: int = 0, workers: int = 4):
    """n sandboxes, one small command each: how many die, and what bubblewrap said."""
    if debug:
        os.environ["SHELL_DEBUG"] = "1"
    print(subprocess.run("ulimit -a | grep -E 'proc|files'; cat /proc/sys/kernel/pid_max /proc/sys/kernel/threads-max /sys/fs/cgroup/pids.max /sys/fs/cgroup/pids/pids.max 2>&1; nproc; id -u; ps -e | wc -l",
                         shell=True, capture_output=True, text=True, executable="/bin/bash"), flush=True)
    code = ("from rl.shell import ShellPool\nimport time, collections\n"
            f"p = ShellPool(timeout=30.0, warm={warm}, workers={workers}, nproc={nproc or None})\nt = time.time(); ids = {{}}\n"
            f"for k in range({n}):\n    ids[p.submit(k, 'echo hi; ls /usr/bin | wc -l')] = k; p.close(k)\n"
            "got = {}\nwhile len(got) < len(ids) and time.time() - t < 300: got.update(p.poll(wait=0.05))\n"
            "c = collections.Counter(v[2] for v in got.values()); print(len(got), 'of', len(ids), dict(c), round(time.time() - t, 1), 's')\n"
            "print([(ids[i], v) for i, v in got.items() if v[2] != 'ok'][:8])\n")
    return run(["python3", "-c", code])


@app.function(image=image, gpu=GPU, cpu=16, memory=98304, volumes={"/rlvol": vol}, timeout=3600)
def budget_test(adapter: str = "rl_modal_r1", prompts: int = 24, n: int = 16):
    """Sampling only, one step each: the base model and a run's latest adapter, each with prompts/ and with prompts_boxed/
    ("Answer with \\boxed{answer} only."). Output folders bt_{base,r1}_{cur,box} on the volume."""
    import shutil
    vol.reload()
    for m in ("base", "r1"):
        for v in ("cur", "box"):
            out = f"/rlvol/out/bt_{m}_{v}"
            shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
            if m == "r1":
                for f in ("adapter.pt", "log.jsonl"):
                    shutil.copy(f"/rlvol/out/{adapter}/{f}", f"{out}/{f}")
            print(f"######## {m} {v}", flush=True)
            os.environ["RL_PROMPTS"] = "/code/prompts" if v == "cur" else "/code/prompts_boxed"
            rc = run(["python3", "scripts/rl_train.py", "--data", "/rlvol/data", "--out", out, "--resume", "--prompts", str(prompts), "--n", str(n),
                      "--no_train", "--one_step", "--keep_rollouts", "1"], log=f"{out}/train.log")
            print(f"######## {m} {v}: exit code {rc}", flush=True)
            vol.commit()


@app.function(image=image, gpu=GPU, cpu=16, memory=98304, volumes={"/rlvol": vol}, timeout=3600)
def chat_test(adapter: str = "rl_modal_r1", prompts: int = 96, n: int = 8, level: int = 2):
    """Sampling only, one step each, on the chat environment (rl/chat.py): the SFT checkpoint and a run's latest adapter.
    Output folders ct_base, ct_rl on the volume (log.jsonl, rollouts_step*.jsonl)."""
    import shutil
    vol.reload()
    for m in ("base", "rl"):
        out = f"/rlvol/out/ct_{m}"
        shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
        if m == "rl":
            shutil.copy(f"/rlvol/out/{adapter}/adapter.pt", f"{out}/adapter.pt")
        print(f"######## {m}", flush=True)
        rc = run(["python3", "scripts/rl_train.py", "--data", "/rlvol/data", "--out", out, "--resume", "--env", "chat", "--level", str(level), "--prompts", str(prompts),
                  "--n", str(n), "--no_train", "--one_step", "--keep_rollouts", "1"], log=f"{out}/train.log")
        print(f"######## {m}: exit code {rc}", flush=True)
        vol.commit()


@app.function(image=image, gpu=GPU, cpu=16, memory=98304, volumes={"/rlvol": vol}, timeout=7200)
def evals(adapter: str = "rl_modal_r1", envs: str = "math_l1,math_l2,math_l3,math_l4,math_l5,gsm8k,mmlu,arc,humaneval,shell",
          problems: int = 512, max_new: int = 2048, effort: str = "high", models: str = "sft,rl"):
    """Benchmarks (rl/evals.py; data in /rlvol/data/evals): one near-greedy and one sampled rollout per problem, for the
    SFT checkpoint and for a run's latest adapter. Output folders ev_sft, ev_rl on the volume (log.jsonl: the eval record)."""
    import shutil
    vol.reload()
    for m in models.split(","):
        out = f"/rlvol/out/ev_{m}"
        shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
        if m == "rl":
            shutil.copy(f"/rlvol/out/{adapter}/adapter.pt", f"{out}/adapter.pt")
        print(f"######## {m}", flush=True)
        rc = run(["python3", "scripts/rl_train.py", "--data", "/rlvol/data", "--out", out, "--resume", "--env", envs, "--eval_only", "--eval_effort", effort,
                  "--eval_problems", str(problems), "--eval_n", "1", "--max_new", str(max_new), "--max_prompt", "2048", "--keep_rollouts", "0"], log=f"{out}/train.log")
        print(f"######## {m}: exit code {rc}", flush=True)
        vol.commit()
