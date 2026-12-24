#!/usr/bin/env python3
"""track.py: keeps the comparison page (aviz "sweeps_ablations_plots") up to date. It runs until it is stopped:

  arun start moe-track --local -- 'python3 -u /root/agents/projects/ratmodel/pretrain/scripts/track.py'

While a run listed in results/live_runs.json is queued or running, every 20 s: ask the run's machine for its state, copy
its step log into results/, rebuild the page (scripts/make_compare.py) and publish it. Otherwise it is idle and only
watches results/live_runs.json, which scripts/launch.py adds runs to. How a machine is asked (scripts/places.py):
  olivia   squeue, and the logs from its logs/ folder
  birget   the run's tmux session (`arun`), and the logs from its logs/ folder; the session of a run that has ended is
           removed, its output stays in logs/<run id>.out
  modal    through birget, where the Modal login is: scripts/modal_fetch.py there returns the log and the status file
After three failed ssh calls in a row to a machine it stops calling that one until results/live_runs.json changes.
The SFT runs of results/sft_runs.json (scripts/sft.py, on birget) are followed the same way: while one's tmux session
runs, its log is copied to results/sft/ every 20 s, and the page's sft/ folder (scripts/make_sft_page.py) is rebuilt.
When a run has finished (and once at its own start) it runs scripts/backup.sh: Olivia's logs/ is copied here (birget is
retired since 24 Dec 2026; places.py refuses it at once).
A failed backup is not retried by itself: the next finished run, or scripts/backup.sh by hand, tries again.
"""
import atexit, io, json, os, subprocess, sys, tarfile, time

sys.dont_write_bytecode = True
from places import L, PLACES, RES, RETIRED, code, fetch_logs, keep, ssh
from local_values import expand

VIZ = "sweeps_ablations_plots"
MAN = os.path.join(RES, "live_runs.json")
PID = os.path.join(RES, ".tracker.pid")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def alive(pid):
    try:
        return b"track.py" in open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        return False


def has_final(run_id):
    try:
        return any(line.startswith('{"final"') for line in open(os.path.join(RES, run_id + ".jsonl")))
    except OSError:
        return False


def read_olivia(runs):
    """{job: Slurm state} of the runs still in the queue; their step logs go to results/."""
    out = ssh("olivia", "squeue -h -u $USER -o '%i %T'; echo ok")
    if out.strip().splitlines()[-1:] != ["ok"]:
        raise RuntimeError("squeue gave no answer")
    queue = dict(l.split() for l in out.splitlines() if len(l.split()) == 2)
    fetch_logs("olivia", [m["log"] for m in runs])
    states = {}
    for m in runs:                       # "job" may be a chain "a,b,c" (a run split into jobs that resume one another)
        got = [queue[j] for j in str(m["job"]).split(",") if j in queue]
        if got:
            states[str(m["job"])] = "RUNNING" if "RUNNING" in got else got[0]
    return states


def read_birget(runs):
    """{job: "RUNNING"} of the runs whose tmux session still has its command running; their step logs go to results/."""
    out = ssh("birget", "tmux -L agents list-sessions -F '#{session_name} #{pane_dead}' 2>/dev/null; echo ok")
    if out.strip().splitlines()[-1:] != ["ok"]:
        raise RuntimeError("tmux gave no answer")
    going = {l.split()[0] for l in out.splitlines() if l.split()[1:] == ["0"]}
    fetch_logs("birget", [m["log"] for m in runs])
    return {str(m["job"]): "RUNNING" for m in runs if m.get("session") in going}


def read_modal(runs):
    """{job: state} of the runs on Modal that are still going, and their step logs into results/. RUNNING while the
    run's status file says so and is fresh (the container rewrites it every 30 s), PENDING while Modal has the call
    but no container is working on it (before its first start, and when Modal took the container away: the call then
    starts again by itself, from the newest checkpoint). Where the call cannot be asked about: PENDING for an hour
    after the start of a run without a status file."""
    blob = ssh("modal", f"cd {code('modal')} && {PLACES['modal']['python']} scripts/modal_fetch.py "
                        + " ".join(m["id"] + (":" + m["call"] if m.get("call") else "") for m in runs), text=False)
    status, going = {}, {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        for member in tf:
            data = tf.extractfile(member).read()
            if member.name.endswith(".status.json"):
                status[member.name[:-len(".status.json")]] = json.loads(data)
            elif member.name.endswith(".call.json"):
                going[member.name[:-len(".call.json")]] = json.loads(data)["going"]
            elif member.name.endswith(".jsonl"):
                keep(member.name, data)
    states = {}
    for m in runs:
        st, call = status.get(m["id"]), going.get(m["id"])
        if st and st["state"] in ("starting", "running") and time.time() - st["time"] < 600:
            states[str(m["job"])] = "RUNNING"
        elif call and not (st and st["state"] in ("finished", "failed")):
            states[str(m["job"])] = "PENDING"
        elif call is None and st is None and time.time() - m.get("submitted", 0) < 3600:
            states[str(m["job"])] = "PENDING"
    return states


READ = dict(olivia=read_olivia, birget=read_birget, modal=read_modal)


SFT = os.path.join(RES, "sft_runs.json")


def sft_round(done):
    """Copy the logs of the SFT runs (results/sft_runs.json) that still run, and one last time those that ended; write
    results/sft_states.json. A run on birget is its arun (tmux) session, one on Olivia its Slurm job ("job").
    Returns whether one still runs. `done`: the ids already copied after their end."""
    try:
        reg = json.load(open(SFT))
    except (OSError, ValueError):
        return False
    todo = [m for m in reg if m["id"] not in done]
    if not todo:
        return False
    going = set()
    for place in sorted({m.get("where", "birget") for m in todo} - set(RETIRED)):     # (a retired place's runs have ended)
        runs = [m for m in todo if m.get("where", "birget") == place]
        if place == "birget":
            out = ssh("birget", "tmux -L agents list-sessions -F '#{session_name} #{pane_dead}' 2>/dev/null; echo ok")
            if out.strip().splitlines()[-1:] != ["ok"]:
                raise RuntimeError("tmux gave no answer")
            alive = {l.split()[0] for l in out.splitlines() if l.split()[1:] == ["0"]}
            going |= {m["id"] for m in runs if m.get("session") in alive}
        else:
            out = ssh(place, "squeue -h -u $USER -o '%i'; echo ok")
            if out.strip().splitlines()[-1:] != ["ok"]:
                raise RuntimeError("squeue gave no answer")
            queued = set(out.split())
            going |= {m["id"] for m in runs if queued & set(str(m.get("job")).split(","))}     # (a job chain "a,b")
        data = ssh(place, "tar cf - --transform 's,.*/,,' " + " ".join(expand(m["log"]) for m in runs) + " 2>/dev/null; true", text=False)
        if data.strip(b"\0"):
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                for member in tf:
                    if member.isfile() and member.name.endswith(".jsonl"):
                        keep(os.path.basename(member.name), tf.extractfile(member).read(), os.path.join(RES, "sft"))
    states = {m["id"]: "running" for m in reg if m["id"] in going}
    json.dump(states, open(os.path.join(RES, "sft_states.json"), "w"))
    done |= {m["id"] for m in todo if m["id"] not in going}
    return bool(states)


RUN_PAGE_T = {}                         # run id -> when its GPU-hours were last read


def run_pages(man):
    """Runs with their own page ("page" in results/live_runs.json, e.g. the December run): GPU-hours from sacct every 5
    minutes (results/<id>.gpuh.json; a job counts for the phase it started in, read from its Slurm output), the page
    (scripts/run23/page.py) rebuilt and published under the "page" name."""
    for m in man:
        if not m.get("page"):
            continue
        rid = m["id"]
        if time.time() - RUN_PAGE_T.get(rid, 0) > 300:
            RUN_PAGE_T[rid] = time.time()
            try:
                jobs = [j for j in str(m["job"]).split(",") if j]
                out = ssh("olivia", "cd " + code("olivia") + " && sacct -X -n -P -o jobid,elapsedraw,alloctres -j " + ",".join(jobs)
                          + "; echo ===; for j in " + " ".join(jobs) + "; do echo \"$j $(grep -m1 -o 'phase [a-z]*' logs/slurm-$j.out 2>/dev/null)\"; done")
                acct, _, ph = out.partition("===")
                phase_of = {l.split()[0]: l.split()[-1] for l in ph.strip().splitlines() if len(l.split()) == 3}
                tot, by = 0.0, {}
                for l in acct.strip().splitlines():
                    f = l.split("|")
                    if len(f) < 3 or not f[1].isdigit():
                        continue
                    g = next((int(x.split("=")[1]) for x in f[2].split(",") if x.startswith("gres/gpu=")), 0)
                    h = int(f[1]) * g / 3600
                    tot += h
                    by[phase_of.get(f[0].split(".")[0], "?")] = by.get(phase_of.get(f[0].split(".")[0], "?"), 0) + h
                tests = float(m.get("tests_gpuh", 0))
                json.dump(dict(total=tot + tests, run=tot, tests=tests, by_phase=by, read=time.strftime("%H:%M")),
                          open(os.path.join(RES, f"{rid}.gpuh.json"), "w"))
            except Exception as ex:                           # noqa: BLE001 (keep the tracker alive)
                say(f"GPU-hours of {rid}: {str(ex)[-200:]}")
        out_dir = os.path.join(L, "report_" + m["page"])
        r = subprocess.run([sys.executable, os.path.join(L, "scripts", "run23", "page.py"), rid, out_dir], cwd=L,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if r.returncode:
            say(f"page of {rid} failed:", r.stdout.strip()[-400:])
            continue
        p = subprocess.run(["aviz", "publish", m["page"], out_dir, "--title", m.get("page_title", m["page"])],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if p.returncode:
            say(f"aviz failed for {m['page']}: " + p.stdout.strip()[-300:])


def publish():
    r = subprocess.run([sys.executable, os.path.join(L, "scripts", "make_compare.py"), os.path.join(L, "report_live")],
                       cwd=L, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode:
        return say("page build failed:", r.stdout.strip()[-400:])
    if os.path.exists(SFT):
        q = subprocess.run([sys.executable, os.path.join(L, "scripts", "make_sft_page.py"), os.path.join(L, "report_live")],
                           cwd=L, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if q.returncode:
            say("SFT page build failed:", q.stdout.strip()[-400:])
    p = subprocess.run(["aviz", "publish", VIZ, os.path.join(L, "report_live"), "--title", VIZ],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    say(r.stdout.strip().split("; MoE runs")[0] if p.returncode == 0 else "aviz failed: " + p.stdout.strip()[-300:])


def backup():
    try:
        r = subprocess.run([os.path.join(L, "scripts", "backup.sh")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=900)
        say((r.stdout.strip().splitlines() or ["backup: no output"])[-1])
    except Exception as ex:                                   # noqa: BLE001 (keep the tracker alive)
        say("backup failed:", ex)


def main():
    olivia_only = "--olivia-only" in sys.argv
    try:
        old = int(open(PID).read())
    except (OSError, ValueError):
        old = 0
    if old and old != os.getpid() and alive(old):
        sys.exit(f"a tracker is already running (pid {old})")
    open(PID, "w").write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(PID) and open(PID).read() == str(os.getpid()) and os.remove(PID))
    say("tracker started")
    if not olivia_only:
        backup()
    else:
        say("Olivia-only tracker: waiting for the shared Olivia SSH login")
    done, gone, fails, last_mt, saved, states = set(), {}, {}, None, None, {}
    sft_done, sft_mt = set(), None
    while True:
        if olivia_only and subprocess.run(["ssh", "-O", "check", "olivia"], stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL).returncode:
            time.sleep(20)
            continue
        try:
            mt = os.path.getmtime(MAN)
            man = json.load(open(MAN))
        except (OSError, ValueError):                         # the file is being replaced
            time.sleep(2)
            continue
        changed = mt != last_mt
        if changed:
            last_mt, fails = mt, {}
        done |= {m["id"] for m in man if m["id"] not in done and has_final(m["id"])}
        if saved is None:
            saved = set(done)                                  # the start-up backup covered these
        elif done - saved:                                     # runs ended since the last backup (their page is published)
            saved = set(done)
            if not olivia_only:
                backup()
        pending = [m for m in man if m["id"] not in done]
        sft_going = False
        if not olivia_only:
            try:
                mt_s = os.path.getmtime(SFT) if os.path.exists(SFT) else None
                if mt_s != sft_mt:                             # the list changed: copy every log of it once more
                    sft_mt, sft_done = mt_s, set()
                    changed = True
                sft_going = sft_round(sft_done)
            except Exception as ex:                           # noqa: BLE001 (keep the tracker alive)
                say(f"could not read the SFT runs: {str(ex)[-300:]}")
        stalled = {place for place in PLACES if fails.get(PLACES[place]["host"], 0) >= 3}
        places = ("olivia",) if olivia_only else PLACES
        asked = {place: [m for m in pending if m.get("where", "olivia") == place] for place in places
                 if place not in stalled and place not in RETIRED}
        if not any(asked.values()):
            if changed or sft_going:
                publish()
            time.sleep(20 if sft_going else 5)
            continue
        fresh = set()                                          # the runs whose state was read in this round
        for place, runs in asked.items():
            if not runs:
                continue
            host = PLACES[place]["host"]
            try:
                got = READ[place](runs)
                fails[host] = 0
                for m in runs:
                    states.pop(str(m["job"]), None)
                states.update(got)
                fresh |= {m["id"] for m in runs}
            except Exception as ex:                           # noqa: BLE001 (keep the tracker alive)
                say(f"could not read {place}: {str(ex)[-300:]}")
                if str(ex).startswith("ssh failed") or isinstance(ex, subprocess.TimeoutExpired):      # not: Modal did not answer
                    fails[host] = fails.get(host, 0) + 1
                    if fails[host] >= 3:
                        say(f"stopped calling {host} until results/live_runs.json changes (is the shared ssh connection down?)")
        state_file = os.path.join(RES, "live_states.json")
        displayed = {str(m["job"]): states[str(m["job"])] for m in pending if str(m["job"]) in states}
        if olivia_only and os.path.exists(state_file):
            previous = json.load(open(state_file))
            for m in pending:
                job = str(m["job"])
                if m.get("where", "olivia") != "olivia" and job in previous:
                    displayed[job] = "TRACKING_PAUSED"
        json.dump(displayed, open(state_file, "w"))
        for m in pending:
            if m["id"] not in fresh:
                continue
            if str(m["job"]) in states:
                gone[m["id"]] = 0
            else:                                              # no longer going: one more copy of the log, then it is done
                gone[m["id"]] = gone.get(m["id"], 0) + 1
                if has_final(m["id"]) or gone[m["id"]] >= 2:
                    done.add(m["id"])
                    if not olivia_only and m.get("session"):   # birget: the ended run's tmux session leaves the navigator
                        try:
                            ssh("birget", f"tmux -L agents kill-session -t '={m['session']}' 2>/dev/null; true")
                        except Exception:                      # noqa: BLE001
                            pass
        publish()
        try:
            run_pages([m for m in pending])
        except Exception as ex:                               # noqa: BLE001 (keep the tracker alive)
            say(f"run pages: {str(ex)[-300:]}")
        time.sleep(20)


if __name__ == "__main__":
    main()
