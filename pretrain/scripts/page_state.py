#!/usr/bin/env python3
"""page_state.py: keeps what the reader changed on the comparison page (row names, hidden and deleted rows, row
colours) in one file on this VPS, so that every device shows the same list.

  arun start moe-page-state --local -- 'python3 -u /root/agents/projects/ratmodel/pretrain_and_sft/scripts/page_state.py'

The page (scripts/compare_template.html) reads the list with GET /state and sends one change at a time with
POST /state. The list is page/rows.json; every change is also appended to page/rows.log.jsonl, so a wrong click can be
undone by hand. "Delete" on the page only marks a row as deleted in that file: no log, run or result is removed, and
"Restore deleted" on the page brings the rows back.

It listens on 127.0.0.1:8381 and is put on the tailnet by
  tailscale serve --bg --https=8446 http://127.0.0.1:8381        (remove: tailscale serve --https=8446 off)
Only the owner of this machine is let in (the same check as the agents web app), and only a page of the
visualization server (port 8443) may write.
"""
import json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(L, "page")
FILE = os.path.join(DIR, "rows.json")
LOG = os.path.join(DIR, "rows.log.jsonl")
PORT = 8381
VIZ_PORT = 8443                       # the pages' origin: https://<this machine>:8443
ALLOW_LOGIN_FILE = os.path.expanduser("~/.config/agents-web/allow_login")
MAX_ROWS, MAX_NAME, MAX_ID = 2000, 120, 160
lock = threading.Lock()


def tailnet_identity():
    """(this machine's tailnet DNS name, the login of its owner): the only host and user let in."""
    d = json.loads(subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, check=True).stdout)
    host = d["Self"]["DNSName"].rstrip(".")
    try:
        login = open(ALLOW_LOGIN_FILE).read().strip()
    except FileNotFoundError:
        if d["Self"].get("Tags"):
            sys.exit(f"page_state: this machine is tagged; put the allowed Tailscale login in {ALLOW_LOGIN_FILE}")
        login = d["User"][str(d["Self"]["UserID"])]["LoginName"]
    return host, login


def blank():
    return dict(rev=0, names={}, hidden={}, deleted={}, hl={})


def load():
    try:
        s = json.load(open(FILE))
    except (OSError, ValueError):
        return blank()
    return {**blank(), **{k: s[k] for k in blank() if k in s}}


def text(v, limit):
    """A string from the page: no control characters, at most `limit` characters."""
    if not isinstance(v, str):
        raise ValueError("not text")
    v = re.sub(r"[\x00-\x1f\x7f]", " ", v).strip()
    if len(v) > limit:
        raise ValueError("too long")
    return v


def apply(s, op):
    """Change the list `s` by one action of the page. Raises ValueError for anything else."""
    kind = op.get("op")
    if kind in ("rename", "hide", "delete", "hl"):
        rid = text(op.get("id"), MAX_ID)
        if not rid:
            raise ValueError("no row")
    if kind == "rename":
        name = text(op.get("name", ""), MAX_NAME)
        if name:
            s["names"][rid] = name
        else:
            s["names"].pop(rid, None)                      # an empty name: back to the name the run was started with
    elif kind == "hide":
        if op.get("on"):
            s["hidden"][rid] = 1
        else:
            s["hidden"].pop(rid, None)
    elif kind == "delete":
        s["deleted"][rid] = 1
    elif kind == "hl":
        slot = op.get("slot")
        if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot <= 8:
            raise ValueError("colour must be 0 to 8")
        s["hl"][rid] = slot
    elif kind == "restore":
        s["deleted"] = {}
    elif kind == "showall":
        s["hidden"] = {}
    elif kind == "reset":
        s.update(names={}, hidden={}, deleted={}, hl={})
    else:
        raise ValueError("unknown action")
    if sum(len(s[k]) for k in ("names", "hidden", "deleted", "hl")) > 4 * MAX_ROWS:
        raise ValueError("too many rows")
    s["rev"] = int(s.get("rev", 0)) + 1
    return s


def change(op, who=""):
    with lock:
        s = apply(load(), op)
        os.makedirs(DIR, exist_ok=True)
        with open(LOG, "a") as fh:
            fh.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), rev=s["rev"], op=op, by=who)) + "\n")
        tmp = FILE + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(s, fh, indent=1)
        os.replace(tmp, FILE)
        return s


class Handler(BaseHTTPRequestHandler):
    server_version = "page-state"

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
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Access-Control-Allow-Origin", ORIGIN)        # the pages' origin, nothing else
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):                                   # the browser's question before a POST from the page: no data
        self.reply(204)

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        if urlparse(self.path).path != "/state":
            return self.reply(404, {"error": "not found"})
        with lock:
            self.reply(200, load())

    def do_POST(self):
        if not self.allowed() or self.headers.get("Origin") != ORIGIN:
            return self.reply(403, {"error": "forbidden"})
        if urlparse(self.path).path != "/state":
            return self.reply(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                raise ValueError("too large")
            op = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(op, dict):
                raise ValueError("not an action")
            self.reply(200, {"ok": True, "state": change(op, "page")})
        except ValueError as ex:
            self.reply(400, {"error": str(ex)})


if __name__ == "__main__":
    if len(sys.argv) > 1:                                   # page_state.py '{"op": "hide", "id": "m1124_...", "on": true}': one change by hand
        print(json.dumps(change(json.loads(sys.argv[1]), "hand")))
        sys.exit(0)
    HOST, LOGIN = tailnet_identity()
    ORIGIN = f"https://{HOST}:{VIZ_PORT}"
    print(time.strftime("%H:%M:%S"), f"page state on 127.0.0.1:{PORT}, file {FILE}, {load()['rev']} changes so far", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
