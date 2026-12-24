#!/usr/bin/env python3
"""The machines a run can go to. Every one of them has the same two folders under its root:

  <root>/claude          this folder's code (src/, scripts/, configs/, the runs' config copies) and logs/, which only
                         exists there: one step log (<run id>.jsonl) and one output file per run
  <root>/data/<corpus>   the corpora (src/config.py names the one in use)

and runs the same command through scripts/run.sh, which brings the software (the sglang container, or on birget a
venv with the same library versions). What differs is how a run is started and asked about:

  olivia   a Slurm job (scripts/run.sbatch), one to four GH200 of a node
  birget   RETIRED since 24 Dec 2026: its code root (<root>/claude, with logs/) and every code copy there are deleted
           (the user approved; the 264 log files are in run_logs/ in git), and this VPS cannot reach birget any more.
           Left there: <root>/data, <root>/cache, <root>/ckpt and the frozen backup experiments/pretrain_claude_backup.
           It was: a tmux session started with `arun`, on free A100s (80 GB); no queue.
  modal    RETIRED with birget: runs were started from birget's copy of the code, where the Modal login is, and the
           Modal volumes were deleted on 5 Dec 2026. It was: a container with one to eight H200 (scripts/modal_app.py).
  Every function below refuses a retired place at once (RuntimeError), instead of waiting on ssh.

  places.py sync olivia            copy the code there (launch.py does this before every run)
  places.py logs                   copy the logs of Olivia into logs/ here (scripts/backup.sh)
"""
import io, os, shlex, subprocess, sys, tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_values import expand, get   # noqa: E402 (the folders: scripts/local.env, README "Local values")

L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(L, "results")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]


def _soft(s):
    """A retired place's path: the value if scripts/local.env has it, else the placeholder (never used)."""
    try:
        return expand(s)
    except SystemExit:
        return s


PLACES = {
    "olivia": dict(host="olivia", root=get("PROJECT") + "/pretrain", gpu="GH200", max_gpus=4,
                   ckpt=get("WORK") + "/pretrain-claude/ckpt"),
    # (retired: every function refuses these two before a path is used; their values are filled in when known)
    "birget": dict(host="birget", root=_soft("$BIRGET_ROOT/train"), gpu="A100", max_gpus=8, ckpt=_soft("$BIRGET_ROOT/train/ckpt")),
    "modal": dict(host="birget", root=_soft("$BIRGET_ROOT/train"), gpu="H200", max_gpus=8,
                  python=_soft("$BIRGET_DATA/system/venvs/mwdf-py311/bin/python")),      # the venv that has the modal package
}
RETIRED = {
    "birget": "birget is retired (24 Dec 2026): its code root and logs/ are deleted and the VPS cannot reach it. "
              "Run on Olivia (on=olivia).",
    "modal": "Modal is retired with birget (24 Dec 2026): runs started from birget's code copy, and the Modal volumes are "
             "deleted. Run on Olivia (on=olivia).",
}
LIVE = [p for p in PLACES if p not in RETIRED]


def check(place):
    """Raise at once for a place that can no longer be used."""
    if place in RETIRED:
        raise RuntimeError(RETIRED[place])
DOWN = ("If this says 'Permission denied' or names a control socket, the shared ssh connection is down: "
        "reconnect the uib session, then run this again.")


def code(place):
    check(place)
    return PLACES[place]["root"] + "/claude"


def ssh(place, cmd, text=True, timeout=240):
    """Standard output of a shell command on the place's machine. Raises RuntimeError when ssh itself fails."""
    check(place)
    r = subprocess.run(SSH + [PLACES[place]["host"], cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                       universal_newlines=text)
    if r.returncode == 255:
        raise RuntimeError("ssh failed: " + (r.stderr if text else r.stderr.decode(errors="replace")).strip()[-300:])
    return r.stdout


def sync(place):
    """The code and the runs' config copies to the place's machine. Only src/, scripts/ and configs/ are made equal
    to the ones here; logs/ there is never touched."""
    check(place)
    r = subprocess.run(["rsync", "-a", "--delete", "-e", " ".join(SSH), "--exclude", "__pycache__", "--include", "/src/***",
                        "--include", "/scripts/***", "--include", "/configs/***", "--include", "/results/",
                        "--include", "/results/*.config.json", "--exclude", "*", L + "/", f"{PLACES[place]['host']}:{code(place)}/"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode:
        raise RuntimeError(f"copying the code to {PLACES[place]['host']} failed: {r.stderr.strip()[-300:]}")


def keep(base, blob, folder=RES):
    """Write <folder>/<base>, unless what is there is longer (a log only grows)."""
    dst = os.path.join(folder, base)
    if os.path.exists(dst) and len(blob) < os.path.getsize(dst):
        return
    tmp = os.path.join(folder, "." + base + ".tmp")
    with open(tmp, "wb") as out:
        out.write(blob)
    os.replace(tmp, dst)


def fetch_logs(place, names):
    """Copy logs/<name>.jsonl of runs on Olivia into results/ (a run that has not started has none yet)."""
    check(place)
    data = ssh(place, f"cd {code(place)} && tar cf - " + " ".join(shlex.quote(f"logs/{n}.jsonl") for n in names) + " 2>/dev/null", text=False)
    if not data.strip(b"\0"):
        return
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for member in tf:
            base = os.path.basename(member.name)
            if member.isfile() and base.endswith(".jsonl"):
                keep(base, tf.extractfile(member).read())


if __name__ == "__main__":
    if sys.argv[1:2] == ["sync"] and sys.argv[2:] and sys.argv[2] in PLACES:
        try:
            sync(sys.argv[2])
        except RuntimeError as ex:
            sys.exit(str(ex))
    elif sys.argv[1:] == ["logs"]:
        # files whose name is already in results/ (the run logs track.py fetches there) are not copied again: the
        # byte-identical duplicates in logs/ were deleted on 5 Dec 2026 at the user's request
        import tempfile
        skip = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        skip.write("".join(f"/{n}\n" for n in sorted(os.listdir(RES)) if os.path.isfile(os.path.join(RES, n))))
        skip.close()
        bad = 0
        for place in ("olivia",):                      # birget's logs/ is gone (24 Dec 2026): its files are in run_logs/
            bad += subprocess.run(["rsync", "-a", "--exclude-from", skip.name, "-e", " ".join(SSH),
                                   f"{PLACES[place]['host']}:{code(place)}/logs/",
                                   os.path.join(L, "logs") + "/"]).returncode != 0
        os.unlink(skip.name)
        sys.exit(bad)
    else:
        sys.exit(__doc__)
