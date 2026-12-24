#!/usr/bin/env python3
"""launch.py [name] [key=value ...]: start one training run with configs/main.json and put it on the page.

  scripts/launch.py                          the main config as it is now, on Olivia
  scripts/launch.py "lr 1.8e-3" lr=0.0018    a name for the row, and config values that differ from the file
  scripts/launch.py "on olivia" on=olivia    on=olivia: where the run goes (scripts/places.py): a Slurm job on GH200s
                                             (GPU-hours of the project). on=birget and on=modal are retired since
                                             24 Dec 2026 and refused at once (no code or logs on birget any more, and
                                             the VPS cannot reach it); their code below is kept for the record.
  scripts/launch.py "second seed" seed=1     seed=N: another random init and training-data order (default 0)
  scripts/launch.py "test" data=mix_v3s_t4096  data=<folder>: train on <root>/data/<folder> instead of the corpus in use
  scripts/launch.py "next on that GPU" on=birget after=m1127_120000   queue behind one running single-GPU job
  scripts/launch.py "no samples" sample_n=0  a value of the config's "run" section for this one run: eval_n, ckpt_n,
                                             sample_n (held-out loss, checkpoints, samples at that many evenly
                                             spaced points of the run, the last at its end; 0: never)
  scripts/launch.py "40 min, lr 1e-3" steps=5212 lr=0.001   steps=N: N steps instead of the config's total_steps
                                             (the same as total_steps=N). Runs of the same step count see the same data.
  scripts/launch.py "bs 512, 4 GPUs" batch_seqs=512 gpus=4   gpus=N: N GPUs of one machine share every step's rows
                                             (src/parallel.py): the same run as on one GPU, in less time. At most 4
                                             on Olivia (one node), 8 on birget and on Modal.
  Add shard=2 for expert sharding or shard=3 for streamed expert gradients on Olivia.
  scripts/launch.py "to 300" stop_after=300  the run's lr schedule (total_steps), but the job ends after 300 steps (a
                                             short test of the start of a run; no held-out loss unless eval_n reaches it)
  scripts/launch.py "continued" resume=m1125_222458@3600 total_steps=18600 ...   resume=<run id>@<step>: a new run that
                                             starts from that run's checkpoint after <step> steps (same model settings;
                                             total_steps counts the steps before the checkpoint too). The checkpoint
                                             must be where the new run goes.

The config file holds the free values only; the fixed ones are in src/config.py, and a key=value here can change any
of them for this one run. It checks the config, keeps a copy of it for this run (results/<id>.config.json, so later
edits of the main config do not reach a run that is still queued), copies the code to the machine, starts the run
and adds it to results/live_runs.json. The tracker (scripts/track.py) then shows it on the aviz page
"sweeps_ablations_plots".
"""
import fcntl, json, math, os, re, shlex, subprocess, sys, time

sys.dont_write_bytecode = True
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, L)
from places import DOWN, PLACES, RES, RETIRED, _soft, code, sync
from local_values import get
from src.config import DATA, data_tag, from_file

MODAL = _soft("$BIRGET_DATA/system/venvs/mwdf-py311/bin/modal")     # (Modal is retired: refused before this is used)
PAGE = f"https://{get('PAGE_HOST')}:8443/v/projects/ratmodel/pretrain/sweeps_ablations_plots/index.html"
MAN = os.path.join(RES, "live_runs.json")


def stop(msg):
    sys.exit("launch: " + msg)


def run(cmd, what):
    """Standard output of a command here (a list) or, as (place, text), of a shell command on that place's machine."""
    if isinstance(cmd, tuple):
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", PLACES[cmd[0]]["host"], cmd[1]]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode:
        stop(f"{what} failed: {r.stderr.strip()[-400:] or r.stdout.strip()[-400:]}\n{DOWN}")
    return r.stdout.strip()


args = sys.argv[1:]
if args and args[0] in ("-h", "--help"):
    sys.exit(__doc__)
name = args.pop(0) if args and "=" not in args[0] else None
if any("=" not in a for a in args):
    stop("after the name, every argument must be key=value")

# ---- what the launch line says about the run itself (the other key=value are config values)
RUN_KEYS = dict(seed=int, eval_n=int, ckpt_n=int, sample_n=int, gpus=int, shard=int, stop_after=int)    # values of the run, not of the model


def one(key, pattern, example):
    """The value of key=... on the launch line, given at most once and of the right form; None without it."""
    found = [a for a in args if a.startswith(key + "=")]
    if len(found) > 1 or (found and not re.fullmatch(pattern, found[0].partition("=")[2])):
        stop(f"give {key}= once, e.g. {example}")
    return found[0].partition("=")[2] if found else None


place = one("on", "|".join(PLACES), "on=birget (olivia, birget or modal)") or "olivia"
if place in RETIRED:
    stop(RETIRED[place])
corpus = one("data", r"[A-Za-z0-9_.-]+", "data=mix_v3s_t4096") or DATA     # data=<folder in <root>/data>: another corpus
                                                       # than the one in use (src/config.py), e.g. a test subset
resume = one("resume", r"m\d{4}_\d{6}@\d+", "resume=m1125_222458@3600")
after = one("after", r"m\d{4}_\d{6}", "after=m1127_120000")
src_run, _, src_step = (resume or "@0").partition("@")
launch_only = [a for a in args if a.partition("=")[0] in ("on", "data", "resume", "after")]
overrides = ["total_" + a if a.startswith("steps=") else a for a in args if a not in launch_only]      # steps=N: total_steps
run_args = [o for o in overrides if o.partition("=")[0] in RUN_KEYS]
for o in run_args:
    key, _, text = o.partition("=")
    try:
        if key == "shard" and int(text) not in (0, 1, 2, 3):
            stop("shard must be 0, 1, 2 or 3")
        if RUN_KEYS[key](text) < 0:
            raise ValueError
    except ValueError:
        stop(f"{key} must be a whole number that is not negative, e.g. {key}=1")

# ---- check the config the same way scripts/train.py reads it
try:
    file_cfg = json.load(open(os.path.join(L, "configs", "main.json")))
except ValueError as ex:
    stop(f"configs/main.json is not valid JSON: {ex}")
try:
    given = [o for o in overrides if o not in run_args]
    if place == "birget" and not any(o.startswith(("micro_seqs=", "micro_tokens=")) for o in given):
        overrides.append("micro_tokens=32768")              # an A100 has 80 GB: 8 rows of 4,096 of the main model
        given.append(overrides[-1])
    cfg, run_values = from_file(file_cfg, given)
except ValueError as ex:
    stop(str(ex))
run_values.update({o.partition("=")[0]: RUN_KEYS[o.partition("=")[0]](o.partition("=")[2]) for o in run_args})
steps, ckpt_n, gpus = min(cfg.total_steps, int(run_values.get("stop_after") or cfg.total_steps)), int(run_values.get("ckpt_n") or 0), int(run_values.get("gpus") or 1)
P = PLACES[place]
if after:
    runs = json.load(open(MAN))
    prev = next((m for m in runs if m["id"] == after and m.get("where") == "birget"), None)
    if place != "birget" or gpus != 1 or not prev or prev.get("gpus", 1) != 1:
        stop("after= needs a single-GPU birget run on each side")
    if any(m.get("after") == after for m in runs):
        stop(f"{after} already has a successor")
if not 1 <= gpus <= P["max_gpus"] or cfg.batch_seqs % gpus:
    stop(f"gpus must be 1 to {P['max_gpus']} on {place} and divide batch_seqs ({cfg.batch_seqs})")
if int(src_step) >= steps:
    stop(f"resume={resume}: total_steps ({steps}) counts the steps before the checkpoint too, so it must be larger")
run_id = "m" + time.strftime("%m%d_%H%M%S")
name = name or ("Main config" + (", " + " ".join(overrides) if overrides else "") + time.strftime(" (%d %b %H:%M)"))
snap = f"results/{run_id}.config.json"
json.dump(file_cfg, open(os.path.join(L, snap), "w"), indent=2)

# ---- copy the code (a run on Modal starts from birget's copy), then start the run
try:
    sync("birget" if place == "modal" else place)
except RuntimeError as ex:
    stop(f"{ex}\n{DOWN}")
# the config values first, then the run's flags (train.py takes no key=value after a flag)
args_txt = " ".join([shlex.quote(o) for o in overrides if o not in run_args]
                    + [f"--{o.partition('=')[0]} {RUN_KEYS[o.partition('=')[0]](o.partition('=')[2])}" for o in run_args])
entry = {}                                                 # what the run list keeps about how this run was started
if place == "modal":
    # the container (scripts/modal_app.py) adds the paths of the corpus, the log and the checkpoints
    out = run((place, f"cd {code(place)} && PYTHONDONTWRITEBYTECODE=1 MOE_GPU=H200:{gpus} {MODAL} run --detach scripts/modal_app.py --run-id {run_id} "
                      f"--corpus {corpus} --train-args {shlex.quote(f'--config {snap} {args_txt}'.strip())}"
                      + (f" --resume-from {resume}" if resume else "")), "starting the run on Modal")
    found = re.search(r"^call (\S+)", out, re.M)
    if not found:
        stop(f"Modal did not return a call id: {out[-400:]}")
    job, entry["call"] = "modal:" + run_id, found.group(1)
    started = f"Started on Modal as \"{name}\" (call {entry['call']}, "
else:
    data_dir = f"{P['root']}/data/{corpus}"
    run((place, f"test -f {data_dir}/train_tokens.bin -a -f {data_dir}/tokenizer.json"), f"finding the corpus {data_dir} on {place}")
    ckpt = f"{P['ckpt']}/{run_id}"
    train = (f"python3 scripts/train.py --config {snap} --log logs/{run_id}.jsonl --out logs/{run_id}.json {args_txt}"
             + (f" --data {data_dir}" if corpus != DATA else "")
             + (f" --ckpt_dir {ckpt}" if ckpt_n or resume else "") + (" --resume" if resume else "")
).strip()
    if resume:
        # that run's checkpoint (in its checkpoint folder on the same machine; one from Modal is copied there first,
        # see the README) becomes this run's first one, and this run's log starts with that run's records up to
        # there (from results/), so the row on the page shows the whole history
        old = os.path.join(RES, src_run + ".jsonl")
        if not os.path.exists(old):
            stop(f"resume={resume}: there is no log results/{src_run}.jsonl")
        head = os.path.join(RES, f".{run_id}.head.jsonl")
        with open(old) as fh, open(head, "w") as out_fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "final" in r or ("bpb" in r and r["step"] >= int(src_step)):
                    break
                out_fh.write(line)
        ck = f"{P['ckpt']}/{src_run}/step_{src_step}.pt"
        run((place, f"test -f {ck} && mkdir -p {code(place)}/logs {ckpt} && (ln {ck} {ckpt}/ 2>/dev/null || cp {ck} {ckpt}/)"),
            f"finding the checkpoint {ck} on {place}")
        run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", head, f"{P['host']}:{code(place)}/logs/{run_id}.jsonl"], "copying the log so far")
        os.remove(head)
    if place == "olivia":
        if run_values.get("shard", 1) in (2, 3):
            # Match the Olivia benchmarks, including the six-row case close to capacity.
            train = "env PYTORCH_ALLOC_CONF=expandable_segments:True " + train
        # the job's time limit in minutes: per step 45 ms, 5.8 ms per row and 75 ms for the optimizer (measured at 2, 64
        # and 512 rows of 2,048 tokens: about 40, 5.0 to 5.5 and 65 to 70; per row of 1,664 tokens, rows of other
        # lengths in proportion), plus start-up and evaluations (5), 1.2 per
        # sample point (64 s for the eight samples) and a minute per checkpoint. With gpus=N every GPU runs 1/N of the
        # rows; summing the gradients takes about 30 ms per GPU.
        # (rows and optimizer of the 12-layer model: other sizes in proportion to the active and to all parameters)
        # (flop_params: a looped layer once per pass; a loop's micro-batches have half the rows, 1.25 times slower per
        # unit of work: 3.66 s per step measured on 29 Nov against 2.99 s from the rule alone)
        act, tot = cfg.flop_params() / 113.8e6, cfg.total_params() / 1387.8e6
        slow = 1.25 if cfg.loops > 1 else 1.0
        limit = (math.ceil((steps - int(src_step)) * (0.045 + cfg.batch_seqs * cfg.ctx / 1664 / gpus * 0.0058 * act * slow + 0.075 * tot
                                                     + (0.03 * gpus * tot if gpus > 1 else 0)) / 60)
                 + 7 + math.ceil(1.2 * act * int(run_values.get("sample_n") or 0)) + ckpt_n)       # 7: start-up, evaluations, quack's tuning (1.5 min)
        # gpus=N: N GPUs of one node, with N times the cores and memory of the job script. --gpus-per-node as well: with
        # --gpus alone Slurm started job 3180254 (26 Nov, 4 asked for) on a node with 2 free GPUs, and train.py stopped at once
        more = f"--nodes=1 --gpus={gpus} --gpus-per-node={gpus} --cpus-per-task={16 * gpus} --mem={160 * gpus}G " if gpus > 1 else ""
        out = run((place, f"cd {code(place)} && mkdir -p logs && sbatch --account={get('ACCOUNT')} --parsable --job-name={run_id} {more}"
                          f"--time={limit // 60:02d}:{limit % 60:02d}:00 scripts/run.sbatch {train}"), "submitting the job")
        found = re.match(r"\d+", out.splitlines()[-1] if out else "")
        if not found:
            stop(f"sbatch did not return a job id: {out[-300:]}")
        job = found.group(0)
        started = f"Submitted job {job} on Olivia as \"{name}\" (time limit {limit} min, "
    else:
        # birget has no queue: the run starts now, in a tmux session of `arun`, on GPUs that hold nothing (it is a
        # shared machine); its output also goes to logs/<run id>.out
        free = [l.split(", ")[0] for l in run((place, "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits"),
                                              "asking birget for its GPUs").splitlines() if int(l.split(", ")[1]) < 100]
        # a run started in the last three minutes may not hold memory on its GPUs yet: those are taken too
        taken = {g for m in json.load(open(MAN)) if m.get("where") == "birget" and time.time() - m.get("submitted", 0) < 180
                 for g in m.get("gpu", "").split(",")}
        free = [g for g in free if g not in taken]
        wait_cmd = ""
        if after:
            lock = f"logs/{after}.out"
            # A running job holds this advisory lock on its own output file. Wait in the kernel until it exits.
            held = run((place, f"cd {code(place)} && test -f {lock} && flock -n -E 73 {lock} true; echo $?"),
                       "checking the predecessor's lock")
            if held != "73":
                stop(f"{after} is not holding its run lock")
            entry.update(gpu=prev["gpu"], after=after)
            wait_cmd = (f"flock {lock} true && "
                        f'test "$(nvidia-smi -i {prev["gpu"]} --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 && ')
        elif len(free) < gpus:
            stop(f"birget has {len(free)} free GPUs now, this run needs {gpus}")
        else:
            entry["gpu"] = ",".join(free[:gpus])
        out = run(["arun", "start", run_id, "-d", code(place), "--",
                   f"{wait_cmd}CUDA_VISIBLE_DEVICES={entry['gpu']} flock logs/{run_id}.out scripts/run.sh {train} 2>&1 | tee logs/{run_id}.out"], "starting the run on birget")
        job, entry["session"] = "birget:" + run_id, re.search(r"session: (\S+)", out).group(1)
        action = f"Queued after {after}" if after else "Started"
        started = f"{action} on birget, GPU {entry['gpu']}, as \"{name}\" ("

# ---- list the run for the page
with open(os.path.join(RES, ".live_runs.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    man = json.load(open(MAN))
    try:                                                   # the reader's list: a deleted row frees its colour, and a
        rows = json.load(open(os.path.join(L, "page", "rows.json")))       # colour chosen on the page counts
    except (OSError, ValueError):
        rows = {}
    gone, picked = rows.get("deleted", {}), rows.get("hl", {})
    used = {picked.get(m["id"], m.get("slot", 0)) for m in man if m["id"] not in gone} 
    slot = next((s for s in range(1, 9) if s not in used), 0)
    man.append(dict(id=run_id, name=name, job=job, log=run_id, slot=slot, lr=cfg.lr, config=snap, overrides=overrides + launch_only,
                    data=data_tag(corpus),                 # the training and held-out files the run uses
                    where=place, **({"gpus": gpus} if gpus > 1 else {}), **entry,
                    submitted=int(time.time()), cfg=json.loads(cfg.to_json())))      # cfg: every value the run uses
    tmp = MAN + ".tmp"
    open(tmp, "w").write("[\n" + ",\n".join(" " + json.dumps(m) for m in man) + "\n]\n")
    os.replace(tmp, MAN)

print(started + (f"{gpus} GPUs, " if gpus > 1 else "") + f"{cfg.active_params() / 1e6:.1f}M active parameters).")
if cfg.lr_scale() != 1:              # lr is the rate at steps_ref steps of batch_ref rows; the run scales it to its length and batch size
    print(f"lr {cfg.lr:g} is the rate of a run of {cfg.steps_ref} steps of {cfg.batch_ref} rows (steps_horizon {cfg.steps_horizon:g}, "
          f"batch_horizon {cfg.batch_horizon:g}): this run of {cfg.total_steps} steps of {cfg.batch_seqs} rows uses {cfg.lr * cfg.lr_scale():.3g}.")
try:
    pid = int(open(os.path.join(RES, ".tracker.pid")).read())
    tracking = b"track.py" in open(f"/proc/{pid}/cmdline", "rb").read()
except (OSError, ValueError):
    tracking = False
if tracking:
    print(f"It appears on the page within half a minute:\n  {PAGE}")
else:
    print("The page tracker is not running, so the page will not update. Ask the claude agent to start it again\n"
          "(arun start moe-track --local -- 'python3 -u " + os.path.join(L, "scripts", "track.py") + "').")
try:
    if json.load(open(os.path.join(RES, ".backup_status.json"))).get("ok") is False:
        print("Note: the last backup (copy of Olivia's logs) failed (results/.backup_status.json). Run scripts/backup.sh once the ssh connection is back.")
except (OSError, ValueError):
    pass
if not slot:
    print("All eight colours are taken: the row is grey until you click its square on the page.")
