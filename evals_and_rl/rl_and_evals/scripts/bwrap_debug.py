"""Why does bwrap die here? Runs it with fewer and fewer options, stderr shown."""
import os, subprocess, sys, tempfile
from rl.shell import bwrap_args
d = tempfile.mkdtemp(dir="/tmp")
for f, t in (("passwd", "agent:x:1000:1000::/home/agent:/bin/bash\n"), ("group", "agent:x:1000:\n"), ("hostname", "sandbox\n")):
    open(os.path.join(d, f), "w").write(t)
full, env = bwrap_args(d)
def drop(a, *opts):
    a = list(a); n = {"--unshare-all": 0, "--die-with-parent": 0, "--new-session": 0, "--hostname": 1, "--uid": 1, "--gid": 1, "--proc": 1, "--dev": 1, "--remount-ro": 1}
    for o in opts:
        while o in a:
            i = a.index(o); del a[i:i + 1 + n[o]]
    return a
tries = [("full", full), ("no proc", drop(full, "--proc")), ("no dev", drop(full, "--dev")), ("no proc/dev", drop(full, "--proc", "--dev")),
         ("no uid/gid", drop(full, "--uid", "--gid")), ("no remount", drop(full, "--remount-ro")),
         ("no hostname", drop(full, "--hostname")),
         ("user+pid+ipc+uts only", ["bwrap", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts"] + drop(full, "--unshare-all")[1:]),
         ("same, no net unshare, bind proc", ["bwrap", "--unshare-user", "--unshare-ipc", "--unshare-uts", "--ro-bind", "/proc", "/proc"] + drop(full, "--unshare-all", "--proc")[1:]),
         ("minimal", ["bwrap", "--ro-bind", "/", "/"]), ("minimal unshare-all", ["bwrap", "--unshare-all", "--ro-bind", "/", "/"]),
         ("minimal +proc", ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "--proc", "/proc"]),
         ("minimal +dev", ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "--dev", "/dev"]),
         ("minimal +tmpfs", ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "--tmpfs", "/tmp"])]
for name, a in tries:
    r = subprocess.run(a + ["bash", "-c", "echo ok $(id -u) $(ls /proc | grep -c '^[0-9]') procs"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"{name:34s} exit {r.returncode}: {r.stdout.strip()[:300]}", flush=True)
print(open("/proc/self/uid_map").read().strip(), "| caps:", [l.strip() for l in open("/proc/self/status") if l.startswith("Cap")][:3])
print("max_user_namespaces", open("/proc/sys/user/max_user_namespaces").read().strip(), "| mounts of /proc:", [l.split()[4:7] for l in open("/proc/self/mountinfo") if " /proc" in l][:6])
