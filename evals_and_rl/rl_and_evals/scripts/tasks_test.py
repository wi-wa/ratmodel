"""tasks_test.py [seeds per family and level]: the self-test of rl/tasks.py in real sandboxes (rl/shell.py). For every
family and level: the reference solution must score 1 (answer tasks: it must print the answer), doing nothing must
score 0 on a state task, and deleting everything must score 0. Prints what fails and a table."""
import sys, time
from rl import tasks as T
from rl.shell import ShellPool

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
pool = ShellPool(timeout=30.0, warm=256)
jobs, key = {}, 0                                                  # id -> (task, what)
t0 = time.perf_counter()
for f in T.FAMILIES:
    for lv in T.LEVELS:
        for seed in range(n):
            for ev in (False, True) if seed == 0 else (False,):
                t = T.task(f, lv, seed, ev)
                tar = T.tar_bytes(t["files"], t["meta"])
                variants = [("solve", t["solution"])] + ([("nothing", "true"), ("wipe", "rm -rf /home/agent/work/* 2>/dev/null; true")] if t["kind"] == "state" else [])
                for what, cmd in variants:
                    key += 1
                    i = pool.submit(key, cmd, tar=tar)
                    if t["kind"] == "state":
                        jobs[pool.submit(key, T.check_command(t))] = (t, what)
                    else:
                        jobs[i] = (t, what)
                    pool.close(key)
got = {}
while len(got) < len(jobs) and time.perf_counter() - t0 < 600:
    got.update({i: r for i, r in pool.poll(wait=0.05).items() if i in jobs})
bad, tab = 0, {}
for i, (t, what) in jobs.items():
    o, code, st = got.get(i, ("(no result)", None, "missing"))
    if t["kind"] == "answer":
        out = [l for l in o.split("\n[exit code")[0].strip().split("\n")]
        score = T.score_answer(t, ", ".join(out) if isinstance(t["answer"], list) else out[-1] if out else "")
    else:
        score = T.parse_score(o)
    ok = (score == 1.0) if what == "solve" else (score == 0.0)
    k = (t["family"], t["level"])
    tab.setdefault(k, [0, 0]); tab[k][0] += ok; tab[k][1] += 1
    if not ok:
        bad += 1
        if bad <= 12:
            print(f"FAIL {t['family']} L{t['level']} seed {t['seed']} {what}: score {score}, {st}, want {t.get('answer')!r}; output: {o[-300:]!r}", flush=True)
for f in T.FAMILIES:
    print(f"{f:10s}", "  ".join(f"L{lv} {tab[(f, lv)][0]}/{tab[(f, lv)][1]}" for lv in T.LEVELS))
print(f"{len(jobs)} checks, {bad} failed, {time.perf_counter() - t0:.1f} s")
pool.shutdown()
