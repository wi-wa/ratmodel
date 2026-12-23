"""shell_test.py [sandboxes] [commands each]: checks of rl/shell.py (isolation, files, limits, timeout) and its speed."""
import os, sys, time
from rl.shell import ShellPool

from rl.shell import user_tasks
mine = user_tasks()
pool = ShellPool(workers=int(os.environ.get("WORKERS", 4)), timeout=3.0, room=int(os.environ.get("ROOM", 200)))
print("my threads on the machine:", mine, "; the sandboxes' limit:", pool.nproc)
def show(c, key=0, **k):
    o, code, st = pool.run(key, c, **k)
    print(f"$ {c}\n{o}\n   -> code {code}, {st}\n", flush=True)
    return o
show("whoami; id; hostname; pwd; echo $HOME; ls -la / | head -20")
show("cd /tmp; touch a b; ls; pwd")
show("pwd; ls /tmp; echo hi > f.txt; cat f.txt | tr a-z A-Z; grep -c h f.txt")
show("cat f.txt; python -c 'import sys; print(sys.version.split()[0]); print(2**100)'; python3 -c 'import sympy, numpy; print(sympy.factorint(360), numpy.__version__)'")
show("ls /data /cluster /Home /root 2>&1 | head; cat /etc/passwd; touch /usr/x; echo x > /etc/passwd; ls /home")
show("curl -s -m 2 https://example.com | head -2; ping -c1 -W1 8.8.8.8 2>&1 | tail -1; ls /dev; nvidia-smi 2>&1 | head -1")
show("ps aux | head; cat /proc/1/cmdline | tr '\\0' ' '; echo; ls /proc | grep -c '^[0-9]'")
show("sleep 30; echo not here")
show("echo after the timeout; ls")
show("exit 3")
show("kill -9 $PPID; sleep 1; echo x")
show("ls; echo the files are gone if the supervisor was killed")
show("seq 1 100000")
show("yes > big; ls -la big | cut -c1-60", timeout=8)
show("python3 -c 'x = bytearray(20 * 2**30)' 2>&1 | tail -1")
show("ulimit -a | head -20")
show("syntax error ( here")
show("cat data/in.txt; ls", key=1, files={"data/in.txt": "line 1\nline 2\n", "README": "hello"})
show("echo 'x' ; cat", key=1)
# (no fork bomb here: one took birget's ssh down on 10 Dec. Bounded stand-ins:)
show("for i in $(seq 1 40); do (sleep 60 &) ; done; echo 40 sleeps left behind", key=2)
show("ps aux | grep -c '[s]leep'; echo sleeps alive in the next call", key=2)
show("n=0; for i in $(seq 1 400); do sleep 2 & n=$((n+1)); done 2>&1 | tail -1; echo tried 400 processes; ps aux | grep -c '[s]leep'", key=3)
print("my threads on the machine now:", user_tasks(), "(before:", mine, ")")
pool.reset(); pool.shutdown()
pool = ShellPool(workers=int(os.environ.get("WORKERS", 4)), timeout=3.0)
pool.reset()

n, m = int(sys.argv[1]) if len(sys.argv) > 1 else 256, int(sys.argv[2]) if len(sys.argv) > 2 else 8
t0 = time.perf_counter(); pool.warm(n)
for k in range(n): pool.submit(("w", k), "true", timeout=120)
got = 0
while got < n: got += len(pool.poll(wait=0.05))
print(f"{n} sandboxes made in {time.perf_counter() - t0:.1f} s", flush=True); pool.reset(); time.sleep(0.5)
cmds = ["ls -la", "echo hello > a.txt; cat a.txt", "pwd; whoami", "grep -c l a.txt", "wc -c a.txt; touch b", "cat a.txt | sort | uniq -c", "python3 -c 'print(sum(range(1000)))'", "ls | wc -l"]
for rnd in range(3):                                               # rounds reuse the sandboxes
    t0 = time.perf_counter()
    ids = {pool.submit((rnd, k), cmds[0]): time.perf_counter() for k in range(n)}
    lat, got, sent = [], 0, {k: 1 for k in range(n)}
    key_of = {i: k for k, i in zip(range(n), ids)}
    bad = 0
    while got < n * m:
        for i, (o, code, st) in pool.poll(wait=0.01).items():
            lat.append(time.perf_counter() - ids[i]); got += 1
            if st != "ok" or code != 0:
                bad += 1
                if bad <= 3: print("FAILED:", repr(o[-300:]), code, st, f"{lat[-1]:.2f} s", flush=True)
            k = key_of[i]
            if sent[k] < m:
                j = pool.submit((rnd, k), cmds[sent[k] % len(cmds)]); ids[j] = time.perf_counter(); key_of[j] = k; sent[k] += 1
    dt = time.perf_counter() - t0
    lat.sort()
    print(f"{n} sandboxes x {m} commands: {dt:.2f} s, {n * m / dt:.0f} commands/s; latency median {1e3 * lat[len(lat) // 2]:.1f} ms, 95% {1e3 * lat[int(.95 * len(lat))]:.1f} ms, max {1e3 * lat[-1]:.0f} ms; {bad} failed")
    t0 = time.perf_counter(); k = pool.reset(); print(f"  reset of {k} keys: {time.perf_counter() - t0:.3f} s", flush=True); time.sleep(0.5)
    o = pool.run(("chk", rnd), "find /tmp /dev/shm /home/agent -mindepth 1 | tr '\\n' ' '; echo; touch /x 2>&1")[0]; print("  a reused sandbox holds:", o.split("\n")[:3]); pool.close(("chk", rnd))
pool.shutdown()
