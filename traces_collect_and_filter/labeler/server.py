#!/usr/bin/env python3
"""Labeling + probe-training server for the kimi-grid page.

  arun start labeler --local -- '/root/agents/projects/ratmodel/traces_collect_and_filter/.venv/bin/python -u /root/agents/projects/ratmodel/traces_collect_and_filter/labeler/server.py'

Labels (token positions the user clicked, per reasoning trace) are the source of truth here, on the VPS:
  labels/labels.json      current labels, rewritten atomically after every click
  labels/labels.log.jsonl every click appended (labels can be rebuilt from it)
  labels/probe.npz        the latest trained probe only (best seed): x = W0b gelu(W2 X + b2) + b0b, X = cat of final
                          hidden states with ctx neighbours; `layers` x x += Wla gelu(Wlb x + blb) + bla; p = sigmoid(w.x + b1)
                          (pre-unembedding); meta holds its settings and final train/val metrics
The labels/ folder is mirrored to birget:/data/students/wiwal2741/experiments/ratmodel/traces/labels/ shortly after each change.

Listens on 127.0.0.1:8386; put on the tailnet with
  tailscale serve --bg --https=8450 http://127.0.0.1:8386      (remove: tailscale serve --https=8450 off)
Only the machine owner's Tailscale login gets in, and only pages of the aviz server (port 8443) may write.
"""
import argparse, contextlib, importlib.machinery, importlib.util, io, json, os, secrets, subprocess, sys, threading, time
import urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ORDER = ("kimi", "qwen", "open_swe", "termgrade", "nemotron", "openresearcher", "openthoughts", "selfref")
EMB_DIRS = [f"emb12/{s}" for s in SRC_ORDER] + sorted(f"emb12/{d}" for d in os.listdir(os.path.join(ROOT, "emb12")) if d not in SRC_ORDER)
NLAYER = DEFAULT_LAYER = 12                                       # only layer 12 is kept: emb12/<source>/L12.npy [T, 2560] fp16 + index.json
DIR = os.path.join(ROOT, "labels")
FILE, LOG, PROBE = (os.path.join(DIR, f) for f in ("labels.json", "labels.log.jsonl", "probe.npz"))
MIRROR = "birget:/data/students/wiwal2741/experiments/ratmodel/traces/labels/"
PORT, VIZ_PORT, HOLDOUT = 8386, 8443, 0.10
ALLOW_LOGIN_FILE = os.path.expanduser("~/.config/agents-web/allow_login")
lock = threading.Lock()
dirty = threading.Event()

# ---------- embeddings: emb12/<source>/L12.npy [T, 2560] (layer 12 only), index.json idx -> (row0, n) ----------
EMBL = [os.path.join(ROOT, d) for d in EMB_DIRS if os.path.exists(os.path.join(ROOT, d, "index.json"))]
IDX = {int(k): (pi, v[0], v[1]) for pi, d in enumerate(EMBL) for k, v in json.load(open(os.path.join(d, "index.json"))).items()}
NTOK = {i: n for i, (_, _, n) in IDX.items()}                    # idx -> n tokens; IDX: idx -> (dir, row0, n)
_MM = {}


def emb(idx, layer=DEFAULT_LAYER):
    """Hidden states (n, 2560) of trace idx at layer 12 (residual stream after block 12); memory-mapped, read on demand."""
    pi, o, n = IDX[idx]
    if (pi, layer) not in _MM:
        _MM[(pi, layer)] = np.load(os.path.join(EMBL[pi], f"L{layer:02d}.npy"), mmap_mode="r")
    return _MM[(pi, layer)][o:o + n]


def holdout(idx, frac=HOLDOUT):
    """Whole trace idx is validation iff its fixed random draw u < frac (same draw as the GPU worker's trace_u), so a
    trace never changes side and a larger fraction contains a smaller one."""
    return np.random.default_rng(1000 + idx).random() < frac


# ---------- labels ----------
def load():
    """labels = positive (1) token positions per trace, neg = negative (0) ones; other tokens are unlabeled."""
    try:
        s = json.load(open(FILE))
        s.setdefault("neg", {})
        return s
    except (OSError, ValueError):
        return {"rev": 0, "labels": {}, "neg": {}}


def save(s):
    tmp = FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(s, fh)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, FILE)


def set_label(op):
    """op = {idx, pos, on, cls}; pos is one token position or a list (shift-click range); cls 1 = positive, 0 = negative.
    on: give these tokens label cls (taking away the other label); off: remove label cls from them."""
    idx, pos, on, cls = op.get("idx"), op.get("pos"), op.get("on"), op.get("cls", 1)
    if cls not in (0, 1) or isinstance(cls, bool):
        raise ValueError("bad class")
    ps = pos if isinstance(pos, list) else [pos]
    if not (isinstance(idx, int) and idx in NTOK and isinstance(on, bool) and 0 < len(ps) <= NTOK.get(idx, 0)
            and all(isinstance(q, int) and not isinstance(q, bool) and 0 <= q < NTOK[idx] for q in ps)):
        raise ValueError("bad label")
    with lock:
        s = load()
        mine, other = ("labels", "neg") if cls == 1 else ("neg", "labels")
        for key, add in ((mine, on), (other, False)):
            if key == other and not on:
                continue
            cur = set(s[key].get(str(idx), []))
            (cur.update if add else cur.difference_update)(ps)
            if cur:
                s[key][str(idx)] = sorted(cur)
            else:
                s[key].pop(str(idx), None)
        s["rev"] += 1
        os.makedirs(DIR, exist_ok=True)
        with open(LOG, "a") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rev": s["rev"], "idx": idx, "pos": pos, "on": on, "cls": cls}) + "\n")
            fh.flush(); os.fsync(fh.fileno())
        save(s)
    dirty.set()
    return s


def mirror_loop():
    """Copy labels/ to birget a few seconds after a change. Stops after a failure (no ssh retry loops)."""
    while True:
        dirty.wait(); time.sleep(5); dirty.clear()
        r = subprocess.run(["rsync", "-a", "--exclude", "*.tmp*", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=15", DIR + "/", MIRROR],
                           capture_output=True, text=True)
        if r.returncode == 24:                         # a file vanished mid-copy (atomic save): copy again next round
            dirty.set(); continue
        if r.returncode:
            print(time.strftime("%H:%M:%S"), "mirror to birget FAILED, stopped mirroring:", r.stderr.strip()[:300], flush=True)
            return


# ---------- probe ----------
def feats(idx, pos, k=0, layer=DEFAULT_LAYER):
    """Inputs of tokens `pos` of trace idx with context k: cat(x[i-k], ..., x[i+k]), zero vectors outside the trace."""
    e = emb(idx, layer); n = len(e)
    if k == 0:
        return e[pos].astype(np.float32)
    out = np.zeros((len(pos), (2 * k + 1) * e.shape[1]), np.float32)
    for j, o in enumerate(range(-k, k + 1)):
        q = pos + o; ok = (q >= 0) & (q < n)
        out[ok, j * e.shape[1]:(j + 1) * e.shape[1]] = e[q[ok]]
    return out


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


HIDDEN = (1, 2, 4, 8, 16, 32, 64)
C_GELU = np.float32(np.sqrt(2 / np.pi))


def gelu(a):
    """tanh approximation of GELU; returns (gelu(a), gelu'(a))."""
    t = np.tanh(C_GELU * (a + 0.044715 * a ** 3))
    return 0.5 * a * (1 + t), 0.5 * (1 + t) + 0.5 * a * (1 - t * t) * C_GELU * (1 + 3 * 0.044715 * a * a)


def class_weights(y, balance):
    if not balance or len(y) == 0 or y.sum() in (0, len(y)):
        return np.ones(len(y), np.float32)
    n, npos = len(y), y.sum()
    return np.where(y == 1, n / (2 * npos), n / (2 * (n - npos))).astype(np.float32)


def metrics(z, y, wt):
    """From logits z: loss (weighted mean log loss, exact like the GPU worker's), pos = mean p on positives, neg = 1 - mean p on negatives,
    bacc = (share of positives with p > .5 + share of negatives with p < .5) / 2."""
    if len(y) == 0:
        return dict(loss=None, pos=None, neg=None, bacc=None, n_pos=0, n_neg=0)
    z = z.astype(np.float64); p = sigmoid(z)
    loss = float((wt * np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z))).mean())
    P, N = p[y == 1], p[y == 0]
    pos = float(P.mean()) if len(P) else None
    neg = float(1 - N.mean()) if len(N) else None
    bacc = float(((P > .5).mean() + (N < .5).mean()) / 2) if len(P) and len(N) else None
    return dict(loss=loss, pos=pos, neg=neg, bacc=bacc, n_pos=int(len(P)), n_neg=int(len(N)))


# ---------- GPU worker on birget (labeler/worker.py) ----------
# "wake up" starts it with arun (run `gpu-worker`, visible in the navigator) on the chosen GPUs and forwards
# 127.0.0.1:8387 on this VPS to its port on birget through the existing ssh master; "shut down" stops it.
AGENT = "projects/ratmodel/traces_collect_and_filter"
BIRGET_DIR = "/data/students/wiwal2741/experiments/ratmodel/traces"
WORKER_PY = "/data/students/wiwal2741/system/venvs/k2horizon/bin/python"
FWD_PORT, RESERVE_GB = 8387, 20
WSTATE = os.path.join(ROOT, "labeler", "worker.json")              # {port, token, gpus, since} of the running worker
GRID_KEYS = ("h", "lr", "wd", "drop_in", "drop_hid", "val_frac", "balance", "ctx", "layers", "layer")
DEFAULT_CFG = dict(h=[16], lr=[1e-2], wd=[1e-4], drop_in=[0.0], drop_hid=[0.0], val_frac=[0.1], balance=[True], ctx=[0],
                   layers=[0], layer=[DEFAULT_LAYER],
                   epochs=600, batch=0, num_seeds=1)
W = {}
wlock = threading.Lock()
LASTJOB = {"id": None, "grid": None, "saved": False, "save_error": None}

_spec = importlib.util.spec_from_loader("arun", importlib.machinery.SourceFileLoader("arun", os.path.expanduser("~/.local/bin/arun")))
arun = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(arun)
arun.agent_path = lambda: AGENT                                     # this server runs in a `_run/` session


def arun_call(fn, **kw):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            fn(argparse.Namespace(**kw))
    except SystemExit as ex:
        raise ValueError(str(ex))
    return buf.getvalue()


def ssh(cmd, input=None, timeout=30):
    try:
        r = subprocess.run(["ssh", "birget", cmd], input=input, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("birget: ssh timed out")
    if r.returncode:
        raise ValueError("birget: " + (r.stderr.strip() or "ssh failed")[:200])
    return r.stdout


_gpu = {"t": 0, "v": None, "err": None}


def gpus():
    """nvidia-smi on birget: [{index, mem_used, mem_total (GB), util (%)}]; cached 2.5 s, failures back off 15 s."""
    if time.time() - _gpu["t"] < (15 if _gpu["err"] else 2.5):
        if _gpu["err"]:
            raise ValueError(_gpu["err"])
        return _gpu["v"]
    try:
        out = ssh("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits", timeout=15)
        v = [dict(index=int(a), mem_used=round(float(b) / 1024, 1), mem_total=round(float(c) / 1024, 1), util=float(d))
             for a, b, c, d in (l.split(", ") for l in out.strip().splitlines())]
        _gpu.update(t=time.time(), v=v, err=None)
        return v
    except Exception as ex:
        _gpu.update(t=time.time(), err=str(ex))
        raise ValueError(str(ex))


def forward(port, on=True):
    subprocess.run(["ssh", "-O", "cancel", "-L", f"127.0.0.1:{FWD_PORT}:127.0.0.1:{port}", "birget"], capture_output=True)
    if on:
        r = subprocess.run(["ssh", "-O", "forward", "-L", f"127.0.0.1:{FWD_PORT}:127.0.0.1:{port}", "birget"], capture_output=True, text=True)
        if r.returncode:
            raise ValueError("port forward failed: " + r.stderr.strip()[:200])


def wcall(path, body=None, raw=False, timeout=30):
    if not W:
        raise ValueError("GPU worker is shut down")
    req = urllib.request.Request(f"http://127.0.0.1:{FWD_PORT}{path}", headers={"X-Token": W["token"]},
                                 data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except urllib.error.HTTPError as ex:
        try:
            raise ValueError(json.loads(ex.read()).get("error", str(ex)))
        except (ValueError, json.JSONDecodeError) as e2:
            raise ValueError(str(e2))
    except Exception as ex:
        raise ValueError("GPU worker not reachable (%s)" % ex.__class__.__name__)
    return data if raw else json.loads(data)


def wake(op):
    g = op.get("gpus")
    if not (isinstance(g, list) and g and len(set(g)) == len(g) and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < 8 for i in g)):
        raise ValueError("choose GPUs")
    with wlock:
        if W:
            raise ValueError("already awake")
        port = 20000 + secrets.randbelow(40000)
        token = secrets.token_hex(24)
        ssh(f"mkdir -p {BIRGET_DIR}/worker && chmod 700 {BIRGET_DIR}/worker && umask 077 && cat > {BIRGET_DIR}/worker/token", input=token)
        r = subprocess.run(["rsync", "-a", os.path.join(ROOT, "labeler", "worker.py"), f"birget:{BIRGET_DIR}/worker/worker.py"], capture_output=True, text=True)
        if r.returncode:
            raise ValueError("copy worker failed: " + r.stderr.strip()[:200])
        try:
            arun_call(arun.cmd_kill, name="gpu-worker")                  # a finished session left from before
        except ValueError:
            pass
        cmd = (f"CUDA_VISIBLE_DEVICES={','.join(map(str, sorted(g)))} {WORKER_PY} -u worker/worker.py --port {port} "
               f"--token-file worker/token --emb {','.join(os.path.relpath(d, ROOT) for d in EMBL)} --reserve-gb {RESERVE_GB}")
        arun_call(arun.cmd_start, name="gpu-worker", dir=BIRGET_DIR, local=False, command=[cmd])
        forward(port)
        W.update(port=port, token=token, gpus=sorted(g), since=time.time())
        with open(WSTATE, "w") as fh:
            json.dump(W, fh)
        os.chmod(WSTATE, 0o600)
    return worker_status()


def shutdown():
    with wlock:
        if not W:
            return worker_status()
        try:
            wcall("/shutdown", {}, timeout=5); time.sleep(1)
        except ValueError:
            pass
        try:
            arun_call(arun.cmd_kill, name="gpu-worker")
        except ValueError:
            pass
        forward(W["port"], on=False)
        try:
            ssh(f"rm -f {BIRGET_DIR}/worker/token")
        except ValueError:
            pass
        W.clear()
        if os.path.exists(WSTATE):
            os.remove(WSTATE)
    return worker_status()


def worker_status():
    if not W:
        return {"state": "asleep"}
    try:
        st = wcall("/status", timeout=5)
    except ValueError as ex:
        st = {"state": "starting" if time.time() - W["since"] < 180 else "unreachable", "error": str(ex)}
    st["gpus"] = W["gpus"]
    return st


def check_cfg(op):
    c = {}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    rules = dict(h=lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 1024, lr=lambda v: num(v) and 0 < v <= 10,
                 wd=lambda v: num(v) and 0 <= v <= 100, drop_in=lambda v: num(v) and 0 <= v < 1, drop_hid=lambda v: num(v) and 0 <= v < 1,
                 val_frac=lambda v: num(v) and 0 < v < 1, balance=lambda v: isinstance(v, bool),
                 ctx=lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 16,
                 layers=lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 16,
                 layer=lambda v: v == NLAYER)                    # only layer-12 embeddings exist
    for k in GRID_KEYS:
        v = op.get(k, DEFAULT_CFG[k])
        v = v if isinstance(v, list) else [v]
        if k == "balance":
            v = [bool(x) if x in (0, 1) else x for x in v]
        if not v or len(v) > 100 or not all(rules[k](x) for x in v):
            raise ValueError("bad value for " + k)
        c[k] = sorted(set(v))
    for k, lo, hi in (("epochs", 1, 100000), ("batch", 0, 10 ** 7), ("num_seeds", 1, 1024)):
        v = op.get(k, DEFAULT_CFG[k])
        if not (isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi):
            raise ValueError("bad value for " + k)
        c[k] = v
    return c


def follow(job_id, grid):
    """Wait for the worker's job; a finished non-grid job's best seed becomes the saved probe (grid jobs save nothing)."""
    while True:
        time.sleep(1.5)
        try:
            j = wcall("/job")
        except ValueError:
            continue
        if j.get("id") != job_id:
            return
        if j.get("running"):
            continue
        if j.get("done") and not grid:
            try:
                data = wcall("/probe", raw=True)
                tmp = PROBE + ".tmp.npz"
                with open(tmp, "wb") as fh:
                    fh.write(data)
                np.load(tmp)                                             # readable before it replaces the old one
                os.replace(tmp, PROBE)
                LASTJOB["saved"] = True
                dirty.set()
            except Exception as ex:
                LASTJOB["save_error"] = str(ex)
        return


def train(op):
    c = check_cfg(op)
    with lock:
        s = load()
    job_id = int(time.time() * 1000)
    grid = any(len(c[k]) > 1 for k in GRID_KEYS)
    wcall("/train", dict(id=job_id, grid={k: c[k] for k in GRID_KEYS}, epochs=c["epochs"], batch=c["batch"],
                         num_seeds=c["num_seeds"], labels=s["labels"], neg=s["neg"], cfg=c, labels_rev=s["rev"]))
    LASTJOB.update(id=job_id, grid=grid, saved=False, save_error=None)
    threading.Thread(target=follow, args=(job_id, grid), daemon=True).start()
    return {"id": job_id, "grid": grid}


def train_view():
    try:
        j = wcall("/job")
    except ValueError as ex:
        return {"error_worker": str(ex)}
    if j.get("id") == LASTJOB["id"]:
        j.update(saved=LASTJOB["saved"], save_error=LASTJOB["save_error"])
    return j


def avg_metrics(ms):
    """Average of per-seed metric dicts (None entries skipped)."""
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms if m[k] is not None]
        out[k] = (int(v[0]) if k.startswith("n_") else float(np.mean(v))) if v else None
    return out


def probe_load():
    if not os.path.exists(PROBE):
        raise ValueError("no probe trained yet")
    return np.load(PROBE)


def probe_logits(p, X):
    """Per-seed logits (S, n) of saved probe p for rows of X (raw final hidden states)."""
    X = X.astype(np.float32)
    if "W0b" in p:                                     # x = W0b gelu(W2 X + b2) + b0b; x += Wla gelu(Wlb x + blb) + bla
        out = []
        for i in range(len(p["W2"])):
            x = gelu(X @ p["W2"][i].T + p["b2"][i])[0] @ p["W0b"][i].T + p["b0b"][i]
            for l in range(p["Wlb"].shape[1]):
                x = x + gelu(x @ p["Wlb"][i, l].T + p["blb"][i, l])[0] @ p["Wla"][i, l].T + p["bla"][i, l]
            out.append(x @ p["w"][i] + p["b1"][i][0])
        return np.stack(out)
    if "Win" in p:                                     # residual probe: z = standardized X; z += mlp_l(z); sigmoid(w.z+b1)
        mu, sd = p["mu"], p["sd"]
        Z0 = (X.reshape(len(X), -1, len(mu)) - mu) / sd
        Z0 = Z0.reshape(len(X), -1)
        out = []
        for i in range(len(p["w"])):
            Z = Z0
            for l in range(p["Win"].shape[1]):
                Z = Z + gelu(Z @ p["Win"][i, l].T + p["bin"][i, l])[0] @ p["Wout"][i, l].T + p["bout"][i, l]
            out.append(Z @ p["w"][i] + p["b1"][i][0])
        return np.stack(out)
    if "W2" not in p:                                  # older linear probe
        return (X @ p["w"] + p["b"])[None]
    W2, b2, w1, b1 = (p[k] for k in ("W2", "b2", "w1", "b1"))
    if W2.ndim == 2:                                   # older single-seed probe
        W2, b2, w1, b1 = W2[None], b2[None], w1[None], b1[None]
    Wl = p["Wl"] if "Wl" in p else np.zeros((len(W2), 0, W2.shape[1], W2.shape[1]), np.float32)
    bl = p["bl"] if "bl" in p else np.zeros((len(W2), 0, W2.shape[1]), np.float32)
    out = []
    for i in range(len(W2)):
        a = gelu(X @ W2[i].T + b2[i])[0]
        for l in range(Wl.shape[1]):                   # extra h -> h layers
            a = gelu(a @ Wl[i, l].T + bl[i, l])[0]
        out.append(a @ w1[i] + b1[i][0])
    return np.stack(out)


def probe_ctx(p):
    """Context k of a saved probe, from its input width (2k+1)*d."""
    w = (p["W2"] if "W2" in p else p["w"] if "Win" in p else p["w"][None]).shape[-1]
    return (w // 2560 - 1) // 2


def probe_layer(p):
    return int(json.loads(str(p["meta"])).get("cfg", {}).get("layer", DEFAULT_LAYER)) if "meta" in p else DEFAULT_LAYER


CHUNK = 256                                            # tokens per feature block: <= 256 x 33 x 2560 x 4 B = 87 MB


def trace_logits(p, idx, pos):
    """Per-seed logits (S, len(pos)) of saved probe p for tokens pos of trace idx, built CHUNK tokens at a time from the
    memory-mapped layer file, so memory stays small for any context and layer."""
    k, layer = probe_ctx(p), probe_layer(p)
    parts = [probe_logits(p, feats(idx, pos[a:a + CHUNK], k, layer)) for a in range(0, len(pos), CHUNK)]
    return np.concatenate(parts, 1) if parts else np.zeros((1, 0), np.float32)


def predict(idx):
    if idx not in NTOK:
        raise ValueError("no embeddings for this trace")
    p = probe_load()
    return [round(float(v), 4) for v in sigmoid(trace_logits(p, idx, np.arange(NTOK[idx]))).mean(0)]   # mean over seeds


def evaluate():
    """Saved probe on the labeled tokens of the validation traces (holdout at its own val fraction), current labels;
    mean of per-seed metrics. Only validation traces are read, chunk by chunk."""
    p = probe_load()
    c = json.loads(str(p["meta"])).get("cfg", {})
    frac = c.get("val_frac", HOLDOUT)
    with lock:
        s = load()
    zs, ys = [], []
    for key in sorted(set(s["labels"]) | set(s["neg"]), key=int):
        idx = int(key)
        if idx not in NTOK or not holdout(idx, frac):
            continue
        lab = np.full(NTOK[idx], -1, np.float32)
        lab[s["neg"].get(key, [])] = 0; lab[s["labels"].get(key, [])] = 1
        pos = np.nonzero(lab >= 0)[0]
        if len(pos):
            zs.append(trace_logits(p, idx, pos)); ys.append(lab[pos])
    if not ys:
        raise ValueError("no labeled validation tokens")
    Z, yva = np.concatenate(zs, 1), np.concatenate(ys)
    wva = class_weights(yva, c.get("balance", True))
    return avg_metrics([metrics(q, yva, wva) for q in Z])


# ---------- http ----------
class Handler(BaseHTTPRequestHandler):
    server_version = "kimi-labeler"

    def log_message(self, fmt, *args):
        pass

    def allowed(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host == HOST and self.headers.get("Tailscale-User-Login") == LOGIN

    def reply(self, code, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.reply(204)

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        u = urlparse(self.path)
        try:
            if u.path == "/labels":
                with lock:
                    return self.reply(200, {**load(), "emb": sorted(NTOK)})
            if u.path == "/predict":
                return self.reply(200, {"p": predict(int(parse_qs(u.query)["idx"][0]))})
            if u.path == "/eval":
                return self.reply(200, evaluate())
            if u.path == "/train":
                return self.reply(200, {"job": train_view() if W else None, "defaults": DEFAULT_CFG})
            if u.path == "/worker":
                st = worker_status()
                try:
                    st["gpu_stats"] = gpus()
                except ValueError as ex:
                    st["gpu_error"] = str(ex)
                return self.reply(200, st)
        except (ValueError, KeyError) as ex:
            return self.reply(400, {"error": str(ex)})
        except Exception as ex:                                        # unexpected: report instead of dropping the request
            return self.reply(500, {"error": "server error: %s: %s" % (ex.__class__.__name__, ex)})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed() or self.headers.get("Origin") != ORIGIN:
            return self.reply(403, {"error": "forbidden"})
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 262144:
                raise ValueError("too large")
            op = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/label":
                s = set_label(op)
                return self.reply(200, {"ok": True, "rev": s["rev"], "pos": s["labels"].get(str(op["idx"]), []), "neg": s["neg"].get(str(op["idx"]), [])})
            if u.path == "/train":
                return self.reply(200, {"ok": True, **train(op)})
            if u.path == "/train/stop":
                return self.reply(200, wcall("/stop", {}))
            if u.path == "/wake":
                return self.reply(200, wake(op))
            if u.path == "/shutdown":
                return self.reply(200, shutdown())
        except (ValueError, KeyError) as ex:
            return self.reply(400, {"error": str(ex)})
        except Exception as ex:                                        # unexpected: report instead of dropping the request
            return self.reply(500, {"error": "server error: %s: %s" % (ex.__class__.__name__, ex)})
        self.reply(404, {"error": "not found"})


def tailnet_identity():
    d = json.loads(subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, check=True).stdout)
    host = d["Self"]["DNSName"].rstrip(".")
    try:
        login = open(ALLOW_LOGIN_FILE).read().strip()
    except FileNotFoundError:
        login = d["User"][str(d["Self"]["UserID"])]["LoginName"]
    return host, login


if __name__ == "__main__":
    HOST, LOGIN = tailnet_identity()
    ORIGIN = f"https://{HOST}:{VIZ_PORT}"
    threading.Thread(target=mirror_loop, daemon=True).start()
    if os.path.exists(WSTATE):                                         # a worker started before this server restarted
        W.update(json.load(open(WSTATE)))
        try:
            forward(W["port"])
        except ValueError as ex:
            print("re-forward to worker failed:", ex, flush=True)
    s = load()
    print(time.strftime("%H:%M:%S"), f"labeler on 127.0.0.1:{PORT}: {len(NTOK)} traces with embeddings, labels rev {s['rev']}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
