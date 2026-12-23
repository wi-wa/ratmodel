"""The sandboxes of rl/shell.py: one process of this file runs many isolated shells, one per key (a rollout), and talks
to the trainer in JSON lines over its stdin and stdout. Standard library only; nothing of the trainer is imported.

A sandbox is a bubblewrap (bwrap) container: new user, mount, pid, net, ipc and uts namespaces; the root is an empty
tmpfs with /usr (and what it needs of /etc) bound read-only, so nothing of the host can be written or, outside /usr,
read; no network. Inside sits a small supervisor loop (bash) that runs each command as a new `bash -c` in
/home/agent/work, as the training traces' shell tool did ("Each call starts a new shell ...; files persist between
calls"), and prints the exit code and an end mark. A command costs a fork (well under a millisecond of this
process's time), not a container. Making a sandbox is the slow part (0.15 s on birget, one at a time in the kernel:
the network namespace), so sandboxes are reused: the root is read-only but for the tmpfs mounts /tmp, /home/agent and
/dev/shm; when a key is closed everything its commands started is killed, those three are emptied (checked) and the
sandbox waits for the next key. A sandbox that cannot be cleaned is killed. "warm" makes sandboxes ahead of use.

in : {"op": "run", "k": key, "i": id, "c": command, "t": seconds, "files": {path: text} or null, "tar": base64 of a
      .tar.gz or null}   (files and tar: unpacked into /home/agent/work when the key gets its sandbox, before the command)
     {"op": "close", "k": key} (after the key's waiting commands have run)    {"op": "reset", "i": id} (closes every key)    {"op": "warm", "n": count}    {"op": "quit"}
out: {"i": id, "o": output + "\\n[exit code N]", "code": N or null, "st": "ok" | "timeout" | "died"}   {"i": id, "reset": n}
"""
import base64, ctypes, json, os, selectors, signal, subprocess, sys, time

CAP = 16384                                                        # bytes kept of a command's output: this much of its head and of its tail

SUPERVISOR = r'''
exec 2>/dev/null
ulimit -c 0 -f %(fsize)d -t %(cpu)d -v %(vmem)d -u %(nproc)d
printf '%(mark)s ready\n'
while IFS= read -r n; do
  IFS= read -r -N "$n" cmd
  cd /home/agent/work 2>/dev/null
  bash -c "$cmd" </dev/null 2>&1
  printf '\n[exit code %%d]\n%(mark)s\n' $?
done
'''


def die_with_parent():
    """(In a child, before exec.) The kernel kills this process when its parent dies, however that happens."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)                     # PR_SET_PDEATHSIG


def children(pid):
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            return [int(x) for x in f.read().split()]
    except OSError:
        return []


def comm(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return ""


def alive(pid):
    """False for a process that is gone or a zombie (killed, not yet collected)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def descendants(pid):
    out, todo = [], children(pid)
    while todo:
        p = todo.pop()
        out.append(p)
        todo += children(p)
    return out


class Box:
    def __init__(self, cfg, key):
        self.key, self.cfg = key, cfg
        self.mark = ("@@end-" + os.urandom(8).hex()).encode()
        sup = SUPERVISOR % dict(fsize=cfg["file_kb"], cpu=cfg["cpu_s"], vmem=cfg["mem_kb"], nproc=cfg["nproc"], mark=self.mark.decode())
        fd = os.open(cfg["args_file"], os.O_RDONLY)               # the options by file: not in the sandbox's process list
        try:
            self.p = subprocess.Popen(["bwrap", "--args", str(fd), "bash", "--norc", "--noprofile", "-c", sup], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=cfg["env"], pass_fds=(fd,), start_new_session=True, preexec_fn=die_with_parent)
        finally:
            os.close(fd)
        os.set_blocking(self.p.stdout.fileno(), False)
        self.queue, self.cur = [], None                             # waiting commands; the running one
        self.init, self.sup = None, None                           # host pids of the sandbox's pid 1 (bwrap) and of the supervisor
        self.head, self.tail, self.cut = b"", b"", 0
        self.deadline, self.killed = None, False
        self.closing = False                                        # the key is done: clean once the waiting commands have run
        self.ready, self.boot = False, b""                         # the supervisor has said it is up; its first bytes

    def send(self):
        """Start the next waiting command."""
        if self.cur is not None or not self.queue or not self.ready:
            return
        self.cur = self.queue.pop(0)
        c = self.cur["c"].encode("utf-8", "replace").replace(b"\0", b"")
        self.head, self.tail, self.cut, self.killed = b"", b"", 0, False
        self.deadline = time.monotonic() + self.cur["t"]
        try:
            self.p.stdin.write(b"%d\n" % len(c) + c)
            self.p.stdin.flush()
        except OSError:
            pass                                                   # the read side reports the death

    def feed(self, data):
        """Output that came. Returns the finished command's (output, exit code) or None."""
        if len(self.head) < CAP:
            k = CAP - len(self.head)
            self.head, data = self.head + data[:k], data[k:]
        if data:
            self.tail += data
            if len(self.tail) > CAP + 64:
                self.cut += len(self.tail) - (CAP + 64)
                self.tail = self.tail[-(CAP + 64):]
        end = b"\n" + self.mark + b"\n"
        whole = self.head + self.tail if not self.cut else self.tail
        if not whole.endswith(end):
            return None
        if self.cut:
            body = self.head + b"\n[... %d bytes cut ...]\n" % self.cut + self.tail[:-len(end)]
        else:
            body = whole[:-len(end)]
        code = None
        i = body.rfind(b"[exit code ")
        if i >= 0:
            try:
                code = int(body[i + 11:body.index(b"]", i)])
            except ValueError:
                pass
        return body.decode("utf-8", "replace"), code

    def others(self):
        """Host pids of everything in the sandbox but its pid 1 and the supervisor: what commands started, with what
        they left in the background (orphans go to pid 1)."""
        if self.init is None:
            ch = children(self.p.pid)
            if len(ch) == 1:
                self.init = ch[0]
                c2 = [c for c in children(self.init) if comm(c) == "bash"]
                self.sup = c2[0] if c2 else None
        if self.init is None or self.sup is None:
            return None
        return [d for d in descendants(self.init) if d != self.sup and alive(d)]

    def interrupt(self):
        """Kill what the commands started (not the supervisor, which then reports the exit code). Returns how many
        processes are left after two rounds (None: the sandbox's processes could not be found)."""
        for i in range(4):
            o = self.others()
            if not o:
                return o if o is None else 0
            for d in o:
                try:
                    os.kill(d, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.002 * (i + 1))                            # (only when something was left: rare)
        o = self.others()
        return None if o is None else len(o)

    def kill(self):
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except OSError:
            pass
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass


CLEAN = ("chmod -R u+rwX /tmp /home/agent /dev/shm 2>/dev/null; find /tmp /home/agent /dev/shm -mindepth 1 -delete 2>/dev/null; "
         "mkdir -p /home/agent/work; [ -z \"$(find /tmp /dev/shm /home/agent -mindepth 1 ! -path /home/agent/work 2>&1 | head -1)\" ] && echo CLEAN-OK")


def tar_commands(b64, chunk=90000):
    """Commands that unpack a base64 .tar.gz into the work folder (a command is one argument of bash: under 128 KB)."""
    out = [f"printf %s '{b64[i:i + chunk]}' >> /tmp/.init.b64" for i in range(0, len(b64), chunk)]
    return out + ["base64 -d /tmp/.init.b64 | tar xzf - -C /home/agent/work; r=$?; rm -f /tmp/.init.b64; exit $r"]


def files_command(files):
    """A command that writes the task's files."""
    parts = []
    for path, text in files.items():
        b = base64.b64encode(text.encode()).decode()
        d = os.path.dirname(path)
        parts.append((f"mkdir -p '{d}' && " if d else "") + f"printf %s '{b}' | base64 -d > '{path}'")
    return "\n".join(parts)


def main():
    cfg = json.loads(sys.argv[1])
    sel = selectors.DefaultSelector()
    inp = sys.stdin.buffer
    os.set_blocking(inp.fileno(), False)
    sel.register(inp, selectors.EVENT_READ, None)
    out = sys.stdout.buffer
    boxes, dead, pending = {}, [], b""
    free, serial = [], [0]                                         # clean sandboxes without a key

    def say(msg):
        out.write(json.dumps(msg).encode() + b"\n")
        out.flush()

    def new_box():
        serial[0] += 1
        box = Box(cfg, ("free", serial[0]))
        sel.register(box.p.stdout, selectors.EVENT_READ, box)
        return box

    def release(box):
        """The key is done with the sandbox: clean it for the next key, or kill it."""
        boxes.pop(box.key, None)
        if box.cur is not None or box.interrupt() != 0:           # a command still runs, or its processes will not die
            return drop(box)
        for q in box.queue:
            if q.get("i") is not None:
                say(dict(i=q["i"], o="[the sandbox was closed]", code=None, st="died"))
        box.closing = False
        box.key = ("cleaning", id(box))
        box.queue = [dict(c=CLEAN, t=20.0, i=None, clean=True)]
        box.send()

    def drop(box):
        if box in free:
            free.remove(box)
        try:
            sel.unregister(box.p.stdout)
        except (KeyError, ValueError):
            pass
        box.kill()
        dead.append(box.p)
        boxes.pop(box.key, None)

    def finish(box, text, code, st):
        cur, box.cur, box.deadline = box.cur, None, None
        if cur.get("clean"):
            if st == "ok" and "CLEAN-OK" in text and len(free) < cfg["keep"]:
                free.append(box)
            else:
                drop(box)
        elif cur.get("i") is not None:
            say(dict(i=cur["i"], o=text, code=code, st=st))

    def fail(box, st, note):
        """The sandbox is gone: answer its running and waiting commands."""
        text = (box.head + box.tail).decode("utf-8", "replace")
        if os.environ.get("SHELL_DEBUG"):
            sys.stderr.write(f"FAIL {st} key={box.key} ready={box.ready} boot={box.boot[-300:]!r} head={box.head[-200:]!r} rc={box.p.poll()} cur={(box.cur or {}).get('c', '')[:40]!r}\n")
        tries = getattr(box, "tries", 0)
        if st == "died" and not box.ready and box.cur is None and tries < 8:
            # bubblewrap itself failed before the supervisor was up (under gVisor its loopback setup fails now and then:
            # "loopback: Failed RTM_NEWADDR"): a new sandbox takes its place and its waiting commands
            was_free, key, queue, closing = box in free, box.key, box.queue, box.closing
            box.queue = []
            drop(box)
            nb = new_box()
            nb.tries = tries + 1
            if was_free:
                free.append(nb)
            else:
                nb.key, nb.queue, nb.closing = key, queue, closing
                boxes[key] = nb
            return
        if box.cur is not None and box.cur.get("clean"):
            box.cur = None
        if box.cur is not None:
            finish(box, text + note, None, st)
        for q in box.queue:
            if q.get("i") is not None:
                say(dict(i=q["i"], o=note.strip(), code=None, st="died"))
        drop(box)

    try:
        loop(cfg, sel, inp, boxes, dead, free, say, drop, release, new_box, finish, fail)
    finally:                                                       # whatever happens, no sandbox outlives this process
        for k in list(sel.get_map().values()):
            if k.data is not None:
                k.data.kill()


def loop(cfg, sel, inp, boxes, dead, free, say, drop, release, new_box, finish, fail):
    pending = b""
    while True:
        now = time.monotonic()
        for sk, _ in sel.select(timeout=0.05):
            data = sk.data
            if data is None:                                       # the trainer
                try:
                    chunk = inp.read()
                except BlockingIOError:
                    chunk = b""
                if chunk == b"":
                    for b in [k.data for k in list(sel.get_map().values()) if k.data is not None]:
                        drop(b)
                    return
                pending += chunk or b""
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    m = json.loads(line)
                    op = m["op"]
                    if op == "run":
                        box = boxes.get(m["k"])
                        if box is None:
                            try:
                                box = free.pop() if free else new_box()
                            except OSError as e:                   # (fork failed: the machine is out of processes for a moment;
                                say(dict(i=m["i"], o=f"[no sandbox: {e}]", code=None, st="died"))   # the command fails, the server lives)
                                continue
                            box.key = m["k"]
                            boxes[m["k"]] = box
                            if m.get("files"):
                                box.queue.append(dict(c=files_command(m["files"]), t=10.0, i=None))
                            for c in tar_commands(m["tar"]) if m.get("tar") else []:
                                box.queue.append(dict(c=c, t=20.0, i=None))
                        box.queue.append(dict(c=m["c"][:cfg["max_cmd"]], t=float(m.get("t") or cfg["timeout"]), i=m["i"]))
                        box.send()
                    elif op == "close":
                        box = boxes.get(m["k"])
                        if box is not None and (box.cur is not None or box.queue):
                            box.closing = True
                        elif box is not None:
                            release(box)
                    elif op == "reset":
                        n = len(boxes)
                        for b in list(boxes.values()):
                            if b.cur is not None:
                                b.cur["i"] = None                  # (its result is not wanted any more)
                            release(b)
                        say(dict(i=m["i"], reset=n))
                    elif op == "warm":
                        for _ in range(max(0, m["n"] - len(free) - len(boxes))):
                            try:
                                free.append(new_box())
                            except OSError:
                                break
                    elif op == "quit":
                        for b in [k.data for k in list(sel.get_map().values()) if k.data is not None]:
                            drop(b)
                        return
            else:
                box = data
                try:
                    chunk = os.read(box.p.stdout.fileno(), 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if chunk == b"":
                    fail(box, "died", "\n[the shell died]")
                    continue
                if not box.ready:
                    box.boot += chunk
                    if box.boot.endswith(box.mark + b" ready\n"):
                        box.ready = True
                        box.send()
                    continue
                if box.cur is None:
                    continue                                       # (output with no command running: dropped)
                r = box.feed(chunk)
                if r is not None:
                    text, code = r
                    if box.killed:
                        text += f"\n[killed: ran longer than {box.cur['t']:g} s]"
                    left = box.interrupt()                         # nothing of a command outlives it
                    if left:                                       # ... or the sandbox goes (processes that multiply)
                        if box.cur.get("clean"):
                            box.cur = None
                            drop(box)
                            continue
                        finish(box, text + "\n[processes were left running; the sandbox was reset]", code, "timeout" if box.killed else "ok")
                        fail(box, "died", "[the sandbox was reset]")
                        continue
                    finish(box, text, code, "timeout" if box.killed else "ok")
                    if box.key in boxes:
                        if box.closing and not box.queue:
                            release(box)
                        else:
                            box.send()
        now = time.monotonic()
        for box in [k.data for k in list(sel.get_map().values()) if k.data is not None]:
            if box.cur is not None and box.deadline is not None and now > box.deadline:
                if os.environ.get("SHELL_DEBUG"):
                    sys.stderr.write(f"TIMEOUT key={box.key} killed={box.killed} cmd={box.cur['c'][:40]!r} head={box.head[-80:]!r} tail={len(box.tail)} mark_in={box.mark in box.head} init={box.init} sup={box.sup} others={box.others()} kids={children(box.init) if box.init else None} t={box.cur['t']}\n")
                if not box.killed and box.interrupt() == 0:
                    box.killed, box.deadline = True, now + 1.0     # the supervisor now reports; if it does not, the sandbox goes
                else:
                    fail(box, "timeout", f"\n[killed: ran longer than {box.cur['t']:g} s; the sandbox was reset]")
        if dead:
            dead[:] = [p for p in dead if p.poll() is None]


if __name__ == "__main__":
    main()
