"""shell_boot.py [n]: how fast sandboxes start (n at once) and stop."""
import sys, time
from rl.shell import ShellPool
n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
pool = ShellPool(timeout=120.0)
t0 = time.perf_counter()
ids = {pool.submit(k, "true"): k for k in range(n)}
lat = []
while len(lat) < n:
    for i, r in pool.poll(wait=0.01).items():
        lat.append(time.perf_counter() - t0)
print(f"{n} sandboxes started: first {lat[0]:.2f} s, median {lat[n // 2]:.2f} s, last {lat[-1]:.2f} s -> {n / lat[-1]:.0f} per second")
t0 = time.perf_counter()
ids = [pool.submit(k, "ls; echo x > f; cat f") for k in range(n)]
got = 0
while got < n:
    got += len(pool.poll(wait=0.01))
print(f"a command in each: {time.perf_counter() - t0:.3f} s -> {n / (time.perf_counter() - t0):.0f} per second")
t0 = time.perf_counter(); pool.reset(); pool.shutdown(); print(f"stopped in {time.perf_counter() - t0:.2f} s")
