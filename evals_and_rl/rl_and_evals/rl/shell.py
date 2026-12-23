"""Isolated shells for rollouts: ShellPool starts a few server processes (rl/shell_server.py), each running many
bubblewrap sandboxes, one per key. submit() returns at once; results are collected with poll(), so the sampler never
waits for a command. See rl/shell_server.py for what a sandbox is.

    pool = ShellPool()
    i = pool.submit(key, "ls -la")          # the key's sandbox is made at its first command
    ... pool.poll() -> {i: (output, exit code or None, "ok" | "timeout" | "died")}
    pool.close(key)                          # the sandbox and its files are gone
"""
import base64, json, os, select, zlib, shutil, site, subprocess, sys, sysconfig, tempfile, time


def bwrap_args(etc_dir, python=None):
    """The bwrap command line of a sandbox (without the program to run)."""
    a = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--hostname", "sandbox", "--uid", "1000", "--gid", "1000",
         "--ro-bind", "/usr", "/usr"]
    for d in ("/bin", "/sbin", "/lib", "/lib64"):
        if os.path.islink(d):
            a += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            a += ["--ro-bind", d, d]
    for f in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/localtime"):
        if os.path.exists(f):
            a += ["--ro-bind", f, f]
    for f in ("passwd", "group", "hostname"):
        a += ["--ro-bind", os.path.join(etc_dir, f), "/etc/" + f]
    a += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home/agent", "--dir", "/home/agent/work", "--dir", "/opt/bin"]
    py = os.path.realpath(python or sys.executable)                # the trainer's interpreter, if it lies in /usr
    pp = []
    if py.startswith("/usr/"):
        a += ["--symlink", py, "/opt/bin/python", "--symlink", py, "/opt/bin/python3"]
        for i, sp in enumerate(p for p in site.getsitepackages() + [sysconfig.get_paths()["purelib"]] if not p.startswith("/usr/") and os.path.isdir(p)):
            if f"/opt/site{i}" not in a:
                a += ["--ro-bind", sp, f"/opt/site{i}"]             # the venv's packages (numpy, sympy, ...), read-only
                pp.append(f"/opt/site{i}")
    a += ["--remount-ro", "/", "--chdir", "/home/agent/work"]   # writable: /tmp, /home/agent, /dev/shm (emptied between keys)
    env = dict(PATH="/opt/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", HOME="/home/agent", USER="agent", LOGNAME="agent", SHELL="/bin/bash",
               TERM="dumb", LC_ALL="C", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp", PWD="/home/agent/work",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if pp:
        env["PYTHONPATH"] = ":".join(pp)
    return a, env


def _die_with_parent():
    import ctypes, signal
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)                     # the servers die with the trainer, the sandboxes with their server


def user_tasks():
    """The user's threads on the machine (what RLIMIT_NPROC counts)."""
    r = subprocess.run(["ps", "-u", str(os.getuid()), "-L", "--no-headers", "-o", "pid"], stdout=subprocess.PIPE)
    return len(r.stdout.splitlines())


class ShellPool:
    def __init__(self, workers=4, timeout=10.0, cpu_s=20, mem_gb=8, file_mb=16, max_cmd=120000, nproc=None, room=6144, warm=0, keep=1536):
        """nproc: the sandboxes' limit on processes (ulimit -u). On old kernels (birget) the limit counts every thread
        the user has on the machine, in or out of a sandbox, so the default is that count now plus `room` (1,024
        sandboxes take 3 each): commands that multiply stop there, far below the kernel's pid_max.
        warm: sandboxes to make now; keep: clean sandboxes kept for reuse at most (more are killed when released)."""
        if nproc is None and os.environ.get("RL_SHELL_NPROC"):     # (Modal: under gVisor any real limit makes forks fail at
            nproc = int(os.environ["RL_SHELL_NPROC"])              # 1,024 sandboxes; the container is the boundary there)
        if nproc is None:
            nproc = user_tasks() + room
        if shutil.which("bwrap") is None:
            raise RuntimeError("bwrap (bubblewrap) is not on this machine: no isolation, so no shell")
        self.etc = tempfile.mkdtemp(prefix="rl_shell_etc_")
        for name, text in (("passwd", "root:x:0:0:root:/root:/bin/bash\nagent:x:1000:1000:agent:/home/agent:/bin/bash\n"),
                           ("group", "root:x:0:\nagent:x:1000:\n"), ("hostname", "sandbox\n")):
            with open(os.path.join(self.etc, name), "w") as f:
                f.write(text)
        args, env = bwrap_args(self.etc)
        with open(os.path.join(self.etc, "args"), "wb") as f:
            f.write(b"\0".join(x.encode() for x in args[1:]) + b"\0")
        cfg = dict(args_file=os.path.join(self.etc, "args"), env=env, timeout=timeout, cpu_s=cpu_s, mem_kb=mem_gb * 2 ** 20, file_kb=file_mb * 1024, max_cmd=max_cmd, nproc=nproc, keep=-(-keep // workers))
        server = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shell_server.py")
        self.procs = [subprocess.Popen([sys.executable, "-I", server, json.dumps(cfg)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       env=dict(PATH=os.environ.get("PATH", "/usr/bin:/bin"), **({"SHELL_DEBUG": "1"} if os.environ.get("SHELL_DEBUG") else {})), close_fds=True, preexec_fn=_die_with_parent) for _ in range(workers)]
        for p in self.procs:
            os.set_blocking(p.stdout.fileno(), False)
        self.buf = [b""] * workers
        self.next_id, self.timeout, self.nproc = 0, timeout, nproc
        self.done = {}
        if warm:
            self.warm(warm)

    def _to(self, key, msg):
        p = self.procs[(key if isinstance(key, int) else zlib.crc32(repr(key).encode())) % len(self.procs)]
        if "k" in msg and not isinstance(key, (int, str)):
            msg["k"] = repr(key)
        self._send(p, json.dumps(msg).encode() + b"\n")

    def _send(self, p, data):
        """Write to a server without blocking on it: while its pipe is full, take in what the servers have written.
        (A blocking write deadlocked: the server was itself blocked writing results into a full pipe to us.)"""
        fd = p.stdin.fileno()
        os.set_blocking(fd, False)
        view = memoryview(data)
        while view:
            try:
                view = view[os.write(fd, view):]
            except BlockingIOError:
                select.select([q.stdout for q in self.procs], [fd], [], 1.0)
                self._read()

    def _read(self):
        for w, p in enumerate(self.procs):
            try:
                chunk = os.read(p.stdout.fileno(), 1 << 20)
            except BlockingIOError:
                continue
            if not chunk:
                raise RuntimeError(f"shell server {w} died (exit code {p.poll()})")
            *lines, self.buf[w] = (self.buf[w] + chunk).split(b"\n")
            for line in lines:
                m = json.loads(line)
                self.done[m["i"]] = ("reset", m["reset"], "ok") if "reset" in m else (m["o"], m["code"], m["st"])

    def submit(self, key, command, timeout=None, files=None, tar=None):
        """files {path: text} or tar (bytes of a .tar.gz): what the key's sandbox starts with (used at its first command only)."""
        self.next_id += 1
        self._to(key, dict(op="run", k=key, i=self.next_id, c=command, t=timeout or self.timeout, files=files,
                           tar=base64.b64encode(tar).decode() if tar else None))
        return self.next_id

    def warm(self, n):
        """Have n sandboxes in all (made in the background; about 60 a second on birget)."""
        for p in self.procs:
            self._send(p, json.dumps(dict(op="warm", n=-(-n // len(self.procs)))).encode() + b"\n")

    def close(self, key):
        self._to(key, dict(op="close", k=key))

    def poll(self, wait=0.0):
        """Results that have come: {id: (output, code, status)} (each given once). wait: seconds to wait for the first."""
        if wait:
            select.select([p.stdout for p in self.procs], [], [], wait)
        self._read()
        out, self.done = self.done, {}
        return out

    def run(self, key, command, timeout=None, files=None, tar=None):
        """Submit and wait (tests)."""
        i = self.submit(key, command, timeout, files, tar)
        got = {}
        while i not in got:
            got.update(self.poll(wait=0.05))
        self.done.update({k: v for k, v in got.items() if k != i})
        return got[i]

    def reset(self):
        """Close every key (the sandboxes are cleaned and reused); results not collected yet are dropped. Returns how
        many keys there were."""
        ids = []
        for p in self.procs:
            self.next_id += 1
            ids.append(self.next_id)
            self._send(p, json.dumps(dict(op="reset", i=self.next_id)).encode() + b"\n")
        got, t0 = {}, time.monotonic()
        while not all(i in got for i in ids) and time.monotonic() - t0 < 30:
            got.update(self.poll(wait=0.05))
        return sum(got[i][1] for i in ids if i in got)

    def shutdown(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"op": "quit"}\n')
                p.stdin.flush()
                p.stdin.close()
            except OSError:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(self.etc, ignore_errors=True)
