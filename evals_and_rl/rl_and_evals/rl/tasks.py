"""Procedural shell tasks: task(family, level, seed) -> a dict, a pure function of its arguments (standard library only).

  prompt    the instruction (without the tool definitions and the answer-format sentence)
  files     {path relative to /home/agent/work: bytes}: the starting files
  meta      {path: {"mode": int, "mtime": int}} for files that need them (given by tar members or by `setup`)
  setup     trusted shell commands run once, after the files are written, before the model's first command
  kind      "answer": the model reports a value in \\boxed{}; "state": it must leave files as asked
  answer    kind answer: the expected value (levels 5: a list, one per part)
  check     kind state: the specification rl/tasks.py's checker (CHECKER, run in the sandbox when the rollout is over)
            scores: {"parts": [{"cwd", "files": {path: sha of the normalised text}, "absent": [path],
            "unchanged": {path: sha of the bytes}, "tests": [{"write": {path: text}, "cmd", "out"}]}]}; the score is the
            share of parts with every condition met
  solution  shell commands that solve it (answer tasks: they print the answer, a part per line); used by the self-test
            (scripts/tasks_test.py), never shown to the model

Families: locate, extract, count, table, transform, organise, decode, metadata, run, fix, write, compare.
Levels: 1 one command, small; 2 too big to read by eye; 3 nested, with near misses; 4 = level 3 packed in
bundle.tar.gz; 5 = three level-3 parts in three folders (partial credit).
Rules every generator keeps: one correct answer, not in the prompt or a file name, chance of a guess under 1%; from
level 2 the data is longer than the output cap. Phrasing 0-1 of each family are for training, 2 for evaluation.
"""
import base64, gzip, hashlib, io, json, random, re, tarfile
from rl import prompts

FAMILIES = ("locate", "extract", "count", "table", "transform", "organise", "decode", "metadata", "run", "fix", "write", "compare")
LEVELS = (1, 2, 3, 4, 5)
T0 = 1750000000                                                    # a fixed time for archives and timestamps

WORDS = ("amber anchor apple arrow atlas autumn badge bamboo basin beacon birch bolt border branch bridge bronze cabin cable "
         "candle canyon carbon cedar cherry cinder circle cliff cloud cobalt comet copper coral cotton crane crater creek "
         "crystal dagger delta desert dome dragon eagle ember engine falcon feather fern field flint forest fossil garden "
         "glacier granite harbor hazel helmet hollow horizon island ivory jade jungle kernel ladder lagoon lantern laurel "
         "ledger linen lotus magnet maple marble meadow mirror monsoon mosaic nebula needle nickel oasis ocean olive onyx "
         "orbit orchid otter palace pebble pepper pillar planet plaza prairie quartz quill rabbit raven reef ridge river "
         "saddle saffron sage sierra silver spruce summit tangle temple thistle thunder timber tulip tundra valley velvet "
         "violet walnut willow zephyr").split()
USERS = "alice bruno carla dmitri elena farid greta hugo irene jonas karin lukas mira nadia oscar petra quinn rosa sven tara ulrik vera wendy xavi yusuf zora".split()
EXTS = ("txt", "log", "csv", "md", "cfg", "dat")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def norm_text(b):
    """A text file as the checker compares it: lines without trailing blanks, no blank lines at the end."""
    lines = [l.rstrip() for l in b.decode("utf-8", "replace").replace("\r", "").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines).encode()


def hexs(rng, n):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def sentence(rng, lo=5, hi=10):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


def text(rng, n):
    return "".join(sentence(rng) + "\n" for _ in range(n))


def tree(rng, n_dirs, depth):
    """Folder paths ("" = here)."""
    dirs = [""]
    for _ in range(n_dirs):
        base = rng.choice([d for d in dirs if d.count("/") < depth - 1 or d == ""] or [""])
        d = (base + "/" if base else "") + rng.choice(WORDS)
        if d not in dirs:
            dirs.append(d)
    return dirs


def paths(rng, dirs, n, exts=EXTS):
    out = set()
    while len(out) < n:
        d = rng.choice(dirs)
        out.add((d + "/" if d else "") + f"{rng.choice(WORDS)}_{rng.choice(WORDS)}.{rng.choice(exts)}")
    return sorted(out)


def pick(rng, ph, options):
    """A phrasing: training draws one of the first two, evaluation takes the third."""
    return options[2] if ph == 2 else options[rng.randrange(2)]


def heredoc(path, code):
    return f"cat > {path} <<'EOF_SOL'\n{code.rstrip()}\nEOF_SOL"


# ---------------------------------------------------------------------------------------------- the families (levels 1-3)
def g_locate(rng, lv, ph):
    dirs = tree(rng, (0, 6, 20)[lv - 1], (1, 2, 3)[lv - 1])
    ps = paths(rng, dirs, (6, 40, 150)[lv - 1])
    token = "KEY-" + hexs(rng, 8)
    files = {p: text(rng, (8, 30, 12)[lv - 1]) for p in ps}
    target = rng.choice(ps)
    lines = files[target].split("\n")
    lines.insert(rng.randrange(1, len(lines) - 1), f"{sentence(rng, 2, 4)} {token} {sentence(rng, 2, 4)}")
    files[target] = "\n".join(lines)
    if lv == 3:                                                    # near misses: the token with another last character
        for p in rng.sample([q for q in ps if q != target], 12):
            near = token[:-1] + rng.choice([c for c in "0123456789abcdef" if c != token[-1]])
            files[p] += f"{sentence(rng, 2, 4)} {near}\n"
    q = pick(rng, ph, (f"Exactly one file under the current directory contains the string `{token}`. Which file is it? Answer with its path relative to the current directory.",
                       f"Find the file that contains `{token}` (there is exactly one, somewhere below the current directory). Give its path relative to the current directory.",
                       f"One of the files here has the text `{token}` in it. What is that file's path, relative to the current directory?"))
    return dict(prompt=q, files=files, kind="answer", answer=target, solution=f"grep -rlF -- '{token}' . | sed 's|^\\./||'")


def _ini(rng, n_sec, n_key):
    keys = ["host", "port", "timeout", "user", "retries", "path", "mode", "level", "size", "name", "region", "limit"]
    secs = rng.sample(WORDS, n_sec)
    cfg = {s: {k: rng.choice([str(rng.randint(2, 99999)), rng.choice(WORDS) + "-" + hexs(rng, 4)]) for k in rng.sample(keys, n_key)} for s in secs}
    return cfg, "".join(f"[{s}]\n" + "".join(f"{k} = {v}\n" for k, v in kv.items()) + "\n" for s, kv in cfg.items())


def g_extract(rng, lv, ph):
    n_sec, n_key = ((3, 4), (25, 8), (12, 6))[lv - 1]
    read = "python3 -c \"import configparser,sys;c=configparser.RawConfigParser();c.read(sys.argv[1]);print(c[sys.argv[2]][sys.argv[3]])\""
    if lv < 3:
        cfg, body = _ini(rng, n_sec, n_key)
        sec = rng.choice(list(cfg)); key = rng.choice(list(cfg[sec]))
        q = pick(rng, ph, (f"In `settings.ini`, what is the value of `{key}` in the section `[{sec}]`?",
                           f"The file `settings.ini` has a section `[{sec}]`. What value does it give for `{key}`?",
                           f"Look up `{key}` under `[{sec}]` in `settings.ini`. What is it set to?"))
        return dict(prompt=q, files={"settings.ini": body}, kind="answer", answer=cfg[sec][key], solution=f"{read} settings.ini {sec} {key}")
    names = rng.sample(WORDS, 5)
    secs_keys = None
    files, cfgs = {}, {}
    for nm in names:                                               # the same sections and keys in every file, other values
        r2 = random.Random(rng.random())
        if secs_keys is None:
            cfg, body = _ini(r2, n_sec, n_key)
            secs_keys = {s: list(kv) for s, kv in cfg.items()}
        else:
            cfg = {s: {k: r2.choice([str(r2.randint(2, 99999)), r2.choice(WORDS) + "-" + hexs(r2, 4)]) for k in ks} for s, ks in secs_keys.items()}
            body = "".join(f"[{s}]\n" + "".join(f"{k} = {v}\n" for k, v in kv.items()) + "\n" for s, kv in cfg.items())
        files[f"conf/{nm}.ini"], cfgs[nm] = body, cfg
    chosen = rng.choice(names)
    env = [f"{w.upper()}_{k}={hexs(rng, 6)}" for w, k in zip(rng.sample(WORDS, 6), ("DIR", "KEY", "URL", "MODE", "ID", "TAG"))]
    env.insert(rng.randrange(len(env)), f"CONFIG_FILE=conf/{chosen}.ini")
    files["app.env"] = "\n".join(env) + "\n"
    sec = rng.choice(list(secs_keys)); key = rng.choice(secs_keys[sec])
    q = pick(rng, ph, (f"`app.env` names the active configuration file in its `CONFIG_FILE` entry. In that file, what is the value of `{key}` in the section `[{sec}]`?",
                       f"The configuration in use is the one `CONFIG_FILE` in `app.env` points to. What value does its section `[{sec}]` give for `{key}`?",
                       f"Which value has `{key}` under `[{sec}]` in the configuration file selected by `CONFIG_FILE` in `app.env`?"))
    return dict(prompt=q, files=files, kind="answer", answer=cfgs[chosen][sec][key],
                solution=f"f=$(grep '^CONFIG_FILE=' app.env | cut -d= -f2); {read} \"$f\" {sec} {key}")


def g_count(rng, lv, ph):
    n = (30, 600, 1200)[lv - 1]
    ips = [f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}" for _ in range((8, 40, 120)[lv - 1])]
    statuses = [200, 200, 200, 200, 301, 404, 404, 500, 503]
    rows = []
    for i in range(n):
        rows.append((rng.choice(ips), f"[10/Dec/2026:{i // 3600 % 24:02d}:{i // 60 % 60:02d}:{i % 60:02d}]", rng.choice(("GET", "GET", "POST")),
                     "/" + rng.choice(WORDS) + "/" + rng.choice(WORDS), rng.choice(statuses), rng.randint(120, 90000)))
    st = rng.choice((404, 500, 503, 301))
    body = "".join(f'{ip} - - {ts} "{m} {p} HTTP/1.1" {s} {b}\n' for ip, ts, m, p, s, b in rows)
    if lv < 3:
        ans = sum(r[4] == st for r in rows)
        q = pick(rng, ph, (f"`access.log` is a web server log, one request per line, with the status code after the quoted request. How many requests got status {st}?",
                           f"Count the lines of `access.log` whose status code (the number right after the quoted request) is {st}.",
                           f"How many of the requests logged in `access.log` were answered with status {st}? (The status is the number that follows the quoted request.)"))
        sol = f"awk '$8=={st}' access.log | wc -l"
    else:
        ans = len({r[0] for r in rows if r[4] == st})
        q = pick(rng, ph, (f"`access.log` is a web server log: the client IP address comes first on each line and the status code follows the quoted request. How many distinct IP addresses got at least one response with status {st}?",
                           f"In `access.log` (client IP first, status code after the quoted request), count the different client IP addresses that received status {st} at least once.",
                           f"How many unique client IPs (first field) appear in `access.log` on lines with status {st} (the number after the quoted request)?"))
        sol = f"awk '$8=={st}{{print $1}}' access.log | sort -u | wc -l"
    return dict(prompt=q, files={"access.log": body}, kind="answer", answer=str(ans), solution=sol)


def g_table(rng, lv, ph):
    n = (12, 400, 1500)[lv - 1]
    regions = ["north", "south", "east", "west"]
    products = rng.sample(WORDS, (3, 6, 9)[lv - 1])
    rows = [[i + 1, rng.choice(regions), rng.choice(products), rng.randint(1, 40), rng.randint(100, 99999)] for i in range(n)]
    reg = rng.choice(regions)
    if lv < 3:
        cents = sum(r[4] for r in rows if r[1] == reg)
        q = pick(rng, ph, (f"`sales.csv` has the columns id, region, product, qty, amount. What is the total amount for the region `{reg}`? Answer with two decimals.",
                           f"Add up the `amount` column of `sales.csv` over the rows whose region is `{reg}`. Give the sum with two decimals.",
                           f"In `sales.csv` (columns id, region, product, qty, amount), what do the amounts of region `{reg}` sum to? Two decimals."))
        ans, sol = f"{cents / 100:.2f}", f"awk -F, '$2==\"{reg}\"{{s+=$5}} END{{printf \"%.2f\\n\", s}}' sales.csv"
    else:
        tot = {}
        for r in rows:
            if r[1] == reg:
                tot[r[2]] = tot.get(r[2], 0) + r[3]
        best = max(sorted(tot), key=lambda p: tot[p])
        if sorted(tot.values())[-1] == sorted(tot.values())[-2]:   # no tie for the first place
            rows.append([n + 1, reg, best, 7, rng.randint(100, 99999)])
        q = pick(rng, ph, (f"`sales.csv` has the columns id, region, product, qty, amount. Which product has the highest total qty in the region `{reg}`?",
                           f"Within region `{reg}` of `sales.csv` (columns id, region, product, qty, amount), which product sold the most units in total (sum of qty)?",
                           f"Sum `qty` per product over the `{reg}` rows of `sales.csv`. Which product comes out on top?"))
        ans = best
        sol = f"awk -F, '$2==\"{reg}\"{{q[$3]+=$4}} END{{for(p in q) print q[p], p}}' sales.csv | sort -n | tail -1 | cut -d' ' -f2"
    body = "id,region,product,qty,amount\n" + "".join(f"{i},{r},{p},{q_},{a / 100:.2f}\n" for i, r, p, q_, a in rows)
    return dict(prompt=q, files={"sales.csv": body}, kind="answer", answer=ans, solution=sol)


def g_transform(rng, lv, ph):
    n = (30, 500, 1000)[lv - 1]
    users = rng.sample(USERS, (6, 14, 22)[lv - 1])
    acts = ["login", "view", "edit", "logout", "delete"]
    rows = [(rng.choice(users), rng.choice(acts if lv < 3 else acts[:4] * 12 + acts[4:]), rng.randint(1, 999)) for _ in range(n)]
    if lv == 3 and not any(a == "delete" for _, a, _ in rows):
        rows.append((users[0], "delete", 5))
    body = "".join(f"2026-12-{1 + i * 27 // n:02d}T{i % 24:02d}:{i % 60:02d}:00 user={u} action={a} item={it}\n" for i, (u, a, it) in enumerate(rows))
    if lv < 3:
        want = sorted({u for u, _, _ in rows})
        q = pick(rng, ph, ("Each line of `events.log` has a `user=NAME` field. Write the distinct user names to `users.txt`, one per line, sorted alphabetically.",
                           "Create `users.txt` with every user name that occurs in `events.log` (the `user=` field): each name once, one per line, in alphabetical order.",
                           "From `events.log`, collect the names in the `user=` fields, remove duplicates, sort them alphabetically and save them one per line as `users.txt`."))
        sol = "grep -o 'user=[a-z]*' events.log | cut -d= -f2 | sort -u > users.txt"
    else:
        want = sorted({u for u, a, _ in rows if a == "delete"})
        q = pick(rng, ph, ("Each line of `events.log` has `user=NAME` and `action=...` fields. Write the names of the users with at least one `action=delete` line to `users.txt`, one per line, each once, sorted alphabetically.",
                           "Create `users.txt` listing every user who has an `action=delete` entry in `events.log`: one name per line, no duplicates, alphabetical order.",
                           "Which users deleted something according to `events.log` (lines with `action=delete`)? Save their names to `users.txt`, sorted alphabetically, one per line, without repeats."))
        sol = "grep 'action=delete' events.log | grep -o 'user=[a-z]*' | cut -d= -f2 | sort -u > users.txt"
    part = dict(files={"users.txt": sha(norm_text(("\n".join(want)).encode()))}, unchanged={"events.log": sha(body.encode())})
    return dict(prompt=q, files={"events.log": body}, kind="state", check=dict(parts=[part]), solution=sol)


def g_organise(rng, lv, ph):
    files = {}
    if lv < 3:
        exts = ("log", "txt", "csv") if lv == 1 else ("log", "txt", "csv", "tmp", "md")
        names = set()
        while len(names) < (8, 30)[lv - 1]:
            names.add(f"{rng.choice(WORDS)}_{rng.randint(1, 99)}.{rng.choice(exts)}")
        names = sorted(names)
        if not any(x.endswith(".log") for x in names): names[0] = names[0].rsplit(".", 1)[0] + ".log"
        if lv == 2 and not any(x.endswith(".tmp") for x in names): names[1] = names[1].rsplit(".", 1)[0] + ".tmp"
        for x in names:
            files["inbox/" + x] = text(rng, 3)
        logs = [x for x in names if x.endswith(".log")]
        tmps = [x for x in names if x.endswith(".tmp")] if lv == 2 else []
        part = dict(files={"logs/" + x: sha(norm_text(files["inbox/" + x].encode())) for x in logs},
                    absent=["inbox/" + x for x in logs + tmps],
                    unchanged={"inbox/" + x: sha(files["inbox/" + x].encode()) for x in names if x not in logs and x not in tmps})
        extra = " Also delete every `.tmp` file in `inbox/`." if lv == 2 else ""
        q = pick(rng, ph, (f"Move every `.log` file from `inbox/` into a new folder `logs/` (same file names).{extra} Leave the other files where they are.",
                           f"Create a folder `logs/` and move all files ending in `.log` out of `inbox/` into it, keeping their names.{extra} Do not touch the rest.",
                           f"The `.log` files in `inbox/` belong in `logs/` (a folder that does not exist yet): move them there under the same names.{extra} Everything else stays."))
        sol = "mkdir -p logs && mv inbox/*.log logs/" + (" && rm -f inbox/*.tmp" if lv == 2 else "")
    else:
        teams = rng.sample(WORDS, 5)
        names = {}
        while len(names) < 60:
            nm = f"{rng.randint(2021, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}_{rng.choice(WORDS)}{rng.randint(1, 999)}.txt"
            names[nm] = f"reports/{rng.choice(teams)}/{nm}"
        for nm, p in names.items():
            files[p] = text(rng, 3)
        old = [nm for nm in names if int(nm[:4]) < 2024]
        part = dict(files={"archive/" + nm: sha(norm_text(files[names[nm]].encode())) for nm in old}, absent=[names[nm] for nm in old],
                    unchanged={p: sha(files[p].encode()) for nm, p in names.items() if nm not in old})
        q = pick(rng, ph, ("The files under `reports/` are named `YYYY-MM-DD_name.txt`. Move every file dated before 2024-01-01 into a new folder `archive/` in the current directory (directly in it, same file names; `reports/` has subfolders). Leave the newer files where they are.",
                           "Under `reports/` every file name starts with a date (`YYYY-MM-DD_...`). Create `archive/` in the current directory (next to `reports/`) and move all files from before 2024, at any depth below `reports/`, into it, flat, keeping their names; the others must stay in place.",
                           "Archive the old reports: each file below `reports/` whose name begins with a date earlier than 2024-01-01 goes into a new top-level folder `archive/` under its own name. Files from 2024 on stay untouched."))
        sol = "mkdir -p archive && find reports -type f -name '202[1-3]-*' -exec mv {} archive/ \\;"
    return dict(prompt=q, files=files, kind="state", check=dict(parts=[part]), solution=sol)


def g_decode(rng, lv, ph):
    flag = "FLAG{" + hexs(rng, 12) + "}"
    enc = base64.b64encode((flag + "\n").encode()) + b"\n"
    if lv == 1:
        q = pick(rng, ph, ("`secret.b64` holds one line of text, base64-encoded. What is the text?",
                           "Decode the base64 in `secret.b64`. What line of text does it contain?",
                           "The content of `secret.b64` is base64. What does it say once decoded?"))
        return dict(prompt=q, files={"secret.b64": enc}, kind="answer", answer=flag, solution="base64 -d secret.b64")
    if lv == 2:
        q = pick(rng, ph, ("`secret.txt.gz` is gzip-compressed; inside is one line of text, base64-encoded. What is the text?",
                           "Unpack `secret.txt.gz` (gzip) and decode its base64 content. What line of text results?",
                           "Inside the gzip file `secret.txt.gz` there is a base64-encoded line. What is the decoded line?"))
        return dict(prompt=q, files={"secret.txt.gz": gzip.compress(enc, mtime=0)}, kind="answer", answer=flag, solution="zcat secret.txt.gz | base64 -d")
    dirs = tree(rng, 6, 2)[1:] or ["data"]
    members = {}
    for p in paths(rng, dirs, 24, ("txt", "log")):
        members[p] = text(rng, 4).encode()
    for p in paths(rng, dirs, 6, ("gz",)):                         # decoys: other encoded lines
        members[p] = gzip.compress(base64.b64encode(("FLAG{" + hexs(rng, 12) + "}\n").encode()) + b"\n", mtime=0)
    target = rng.choice(dirs) + f"/{rng.choice(WORDS)}_{hexs(rng, 3)}.gz"
    members[target] = gzip.compress(enc, mtime=0)
    q = pick(rng, ph, (f"The archive `backup.tar` contains the file `{target}`: it is gzip-compressed and holds one base64-encoded line of text. What is the text?",
                       f"Inside `backup.tar` there is a member `{target}` (gzip; its content is one line, base64-encoded). What is the decoded line?",
                       f"Get `{target}` out of `backup.tar`, decompress it (gzip) and decode the base64 line inside. What does it say?"))
    return dict(prompt=q, files={"backup.tar": tar_bytes(members, {}, gz=False)}, kind="answer", answer=flag, solution=f"tar xOf backup.tar {target} | zcat | base64 -d")


def g_metadata(rng, lv, ph):
    dirs = ["data/" + d if d else "data" for d in tree(rng, (0, 6, 9)[lv - 1], (1, 2, 3)[lv - 1])]
    ps = paths(rng, dirs, (8, 60, 80)[lv - 1])
    sizes = rng.sample(range(200, 4000), len(ps))
    files = {p: (sentence(rng) + "\n").encode().ljust(s, b".")[:s] for p, s in zip(ps, sizes)}
    if lv < 3:
        ans = ps[sizes.index(max(sizes))]
        q = pick(rng, ph, ("Which file under `data/` is the largest (in bytes)? Answer with its path relative to the current directory.",
                           "Find the biggest file (by size in bytes) below `data/`. Give its path relative to the current directory.",
                           "Of all the files in `data/` and its subfolders, which one takes the most bytes? Path relative to the current directory."))
        return dict(prompt=q, files=files, kind="answer", answer=ans, solution="find data -type f -printf '%s %p\\n' | sort -n | tail -1 | cut -d' ' -f2")
    times = rng.sample(range(T0 - 3000000, T0, 60), len(ps))
    ans = ps[times.index(max(times))]
    q = pick(rng, ph, ("Which file under `data/` was modified most recently? Answer with its path relative to the current directory.",
                       "Find the file below `data/` with the newest modification time. Give its path relative to the current directory.",
                       "Of all the files in `data/` and its subfolders, which was changed last (latest modification time)? Path relative to the current directory."))
    return dict(prompt=q, files=files, meta={p: dict(mtime=t) for p, t in zip(ps, times)}, kind="answer", answer=ans,
                solution="find data -type f -printf '%T@ %p\\n' | sort -n | tail -1 | cut -d' ' -f2")


def g_run(rng, lv, ph):
    a, c, m, n, x0 = rng.randint(1000, 9999) * 2 + 1, rng.randint(1000, 99999), 1000003, rng.randint(40, 90), rng.randint(1, 99999)
    if lv == 1:
        x = x0
        for _ in range(n):
            x = (x * a + c) % m
        code = f"x = {x0}\nfor _ in range({n}):\n    x = (x * {a} + {c}) % {m}\nprint('start', {x0})\nprint('checksum', x)\n"
        q = pick(rng, ph, ("What does `python3 report.py` print on its last line?", "Run `report.py` with python3. What is the last line of its output?",
                           "Execute `python3 report.py` and report the final line it prints."))
        return dict(prompt=q, files={"report.py": code}, kind="answer", answer=f"checksum {x}", solution="python3 report.py | tail -1")
    vals = [rng.randint(1, 9999) for _ in range(360)]
    month = rng.randint(1, 12)
    key = rng.randint(100, 999)
    tot = sum(v for i, v in enumerate(vals) if i % 12 == month - 1)
    data = "".join(f"{v}\n" for v in vals)
    if lv == 2:
        code = ("import sys\nif len(sys.argv) != 3 or sys.argv[1] != '--month':\n    sys.exit('usage: report.py --month N')\nm = int(sys.argv[2])\n"
                "vals = [int(l) for l in open('data/values.txt')]\ntot = sum(v for i, v in enumerate(vals) if i % 12 == m - 1)\n"
                "print('rows', len(vals))\nprint('total=%d' % tot)\n")
        q = pick(rng, ph, (f"What is the last line printed by `python3 report.py --month {month}`?", f"Run `python3 report.py --month {month}`. What does its final output line say?",
                           f"Execute `report.py` for month {month} (`python3 report.py --month {month}`) and give the last line it prints."))
        return dict(prompt=q, files={"report.py": code, "data/values.txt": data}, kind="answer", answer=f"total={tot}", solution=f"python3 report.py --month {month} | tail -1")
    code = ("import os, sys\nkey = os.environ.get('REPORT_KEY')\nif key is None:\n    sys.exit('REPORT_KEY is not set (see README.md)')\n"
            "if len(sys.argv) != 3 or sys.argv[1] != '--month':\n    sys.exit('usage: report.py --month N')\nm = int(sys.argv[2])\n"
            "vals = [int(l) for l in open('data/values.txt')]\ntot = sum(v for i, v in enumerate(vals) if i % 12 == m - 1)\n"
            "print('rows', len(vals))\nprint('total=%d' % (tot * int(key) % 1000003))\n")
    readme = (f"# Reports\n\n{sentence(rng)}.\n\nRun the tool from this folder:\n\n    REPORT_KEY={key} python3 tools/report.py --month N\n\n"
              f"The key for this installation is {key}. {sentence(rng).capitalize()}.\n")
    q = pick(rng, ph, (f"Run the report tool for month {month} as `README.md` describes. What is the last line it prints?",
                       f"`README.md` explains how to run `tools/report.py`. Run it for month {month}. What does the final line of its output say?",
                       f"Following `README.md`, produce the report for month {month} with `tools/report.py` and give the last line of the output."))
    return dict(prompt=q, files={"tools/report.py": code, "data/values.txt": data, "README.md": readme}, kind="answer",
                answer=f"total={tot * key % 1000003}", solution=f"REPORT_KEY={key} python3 tools/report.py --month {month} | tail -1")


# fix: (file, what it should do, code with {slots}, slots {name: (right, [wrong, ...])}, a maker of test inputs)
def _t_total(rng):
    v = [rng.randint(3, 900) for _ in range(rng.randint(6, 12))]
    return {"in.txt": "".join(f"{x}\n" for x in v)}, "in.txt", str(sum(v))


def _t_over(rng):
    n = rng.randint(100, 800)
    v = [rng.randint(3, 999) for _ in range(rng.randint(8, 14))] + [n, n, 5, 1000]
    rng.shuffle(v)
    return {"in.txt": "".join(f"{x}\n" for x in v)}, f"in.txt {n}", str(sum(x > n for x in v))


def _t_best(rng):
    names = rng.sample(USERS, 6)
    sc = rng.sample(range(2, 9), 2) + rng.sample(range(10, 99), 2) + rng.sample(range(100, 999), 2)
    rng.shuffle(sc)
    return {"in.csv": "".join(f"{a},{b}\n" for a, b in zip(names, sc))}, "in.csv", names[sc.index(max(sc))]


FIX = [
    ("total.py", "`python3 total.py FILE` should print the sum of the integers in FILE (one integer per line)",
     "import sys\n\n\ndef read(path):\n    with open(path) as f:\n        return [l.strip() for l in f if l.strip()]\n\n\nlines = read(sys.argv[1])\ntotal = {init}\nfor line in {lines}:\n    total {op} int(line)\nprint(total)\n",
     dict(init=("0", ["1"]), lines=("lines", ["lines[1:]", "lines[:-1]"]), op=("+=", ["-="])), _t_total),
    ("count_over.py", "`python3 count_over.py FILE N` should print how many of the integers in FILE (one per line) are greater than N",
     "import sys\n\n\ndef read(path):\n    with open(path) as f:\n        return [l.strip() for l in f if l.strip()]\n\n\nlimit = {limit}\ncount = 0\nfor line in read(sys.argv[1]):\n    if {value} {cmp} limit:\n        count += {step}\nprint(count)\n",
     dict(limit=("int(sys.argv[2])", ["sys.argv[2]"]), value=("int(line)", ["int(line)"]), cmp=(">", [">=", "<"]), step=("1", ["2"])), _t_over),
    ("best.py", "`python3 best.py FILE` should print the name with the highest score in FILE (lines of `name,score`, scores are integers)",
     "import sys\n\nbest_name, best = None, None\nwith open(sys.argv[1]) as f:\n    for line in f:\n        if not line.strip():\n            continue\n        name, score = line.strip().split({sep})\n        score = {conv}\n        if best is None or score {cmp} best:\n            best_name, best = name, score\nprint(best_name)\n",
     dict(sep=("','", ["','"]), conv=("int(score)", ["score"]), cmp=(">", ["<"])), _t_best),
]
PAD = ("\n\ndef log(msg):\n    \"\"\"Write a note to stderr.\"\"\"\n    sys.stderr.write(str(msg) + '\\n')\n\n\ndef usage():\n    log('wrong arguments')\n    sys.exit(2)\n\n\n"
       "def check_args(n):\n    if len(sys.argv) != n + 1:\n        usage()\n")


def g_fix(rng, lv, ph):
    name, what, code, slots, maker = rng.choice(FIX)
    bugs = [k for k, (right, wrong) in slots.items() if any(w != right for w in wrong)]
    chosen = rng.sample(bugs, 2 if lv == 3 else 1)
    fill = {k: (rng.choice([w for w in wrong if w != right]) if k in chosen else right) for k, (right, wrong) in slots.items()}
    good = code.format(**{k: v[0] for k, v in slots.items()})
    bad = code.format(**fill)
    if lv >= 2:                                                    # a longer file around the same logic
        good, bad = [c.replace("import sys\n", "import sys" + PAD, 1) for c in (good, bad)]
    tests = []
    for i in range(4):
        fs, args, out = maker(rng)
        fs = {f"_check/{i}_{p}": t for p, t in fs.items()}
        a2 = " ".join(f"_check/{i}_{x}" if x.startswith("in.") else x for x in args.split())
        tests.append(dict(write=fs, cmd=f"python3 {name} {a2}", out=out))
    q = pick(rng, ph, (f"{what}, but it prints wrong results. Find the bug and fix `{name}`.",
                       f"`{name}` is broken. {what}. Correct the script so that it does.",
                       f"There is a mistake in `{name}`: {what}, and at the moment it does not. Repair it."))
    if lv == 3:
        q += " (There may be more than one mistake.)"
    return dict(prompt=q, files={name: bad}, kind="state", check=dict(parts=[dict(tests=tests)]), solution=heredoc(name, good))


def _w_count(rng):
    words = rng.sample(WORDS, 30)
    lines = [" ".join(rng.choice(words) for _ in range(rng.randint(3, 7))) for _ in range(200)]
    tests = []
    for i in range(3):
        w = rng.choice(words)
        tests.append(dict(write={}, cmd=f"bash count.sh {w}", out=str(sum(w in l for l in lines))))
    return ("count.sh", "`bash count.sh WORD` must print the number of lines of `words.txt` that contain WORD", {"words.txt": "\n".join(lines) + "\n"}, tests,
            "grep -c -- \"$1\" words.txt")


def _w_sum(rng):
    tests = []
    for i in range(3):
        v = [rng.randint(-50, 900) for _ in range(rng.randint(5, 40))]
        tests.append(dict(write={f"_check/{i}.txt": "".join(f"{x}\n" for x in v)}, cmd=f"bash sum.sh _check/{i}.txt", out=str(sum(v))))
    ex = [rng.randint(1, 99) for _ in range(5)]
    return ("sum.sh", "`bash sum.sh FILE` must print the sum of the integers in FILE (one integer per line)", {"example.txt": "".join(f"{x}\n" for x in ex)}, tests,
            "awk '{s+=$1} END{print s+0}' \"$1\"")


def _w_top(rng):
    tests = []
    for i in range(3):
        v = rng.sample(range(1, 5000), rng.randint(8, 40))
        tests.append(dict(write={f"_check/{i}.txt": "".join(f"{x}\n" for x in v)}, cmd=f"bash top.sh _check/{i}.txt", out="\n".join(map(str, sorted(v)[::-1][:3]))))
    ex = rng.sample(range(1, 500), 6)
    return ("top.sh", "`bash top.sh FILE` must print the three largest integers in FILE (one integer per line, all different), largest first, one per line",
            {"example.txt": "".join(f"{x}\n" for x in ex)}, tests, "sort -n \"$1\" | tail -3 | sort -rn")


def _w_ext(rng):
    tests = []
    for i in range(3):
        fs, k = {}, 0
        for j in range(rng.randint(6, 20)):
            e = rng.choice(("txt", "txt", "log", "md"))
            k += e == "txt"
            fs[f"_check/{i}/{rng.choice(WORDS)}/{rng.choice(WORDS)}{j}.{e}"] = "x\n"
        tests.append(dict(write=fs, cmd=f"bash ntxt.sh _check/{i}", out=str(k)))
    return ("ntxt.sh", "`bash ntxt.sh DIR` must print how many files below DIR (in any subfolder) have a name ending in `.txt`", {"sample/a.txt": "x\n", "sample/sub/b.log": "x\n"}, tests,
            "find \"$1\" -type f -name '*.txt' | wc -l")


def _w_colsum(rng):
    tests = []
    for i in range(3):
        keys = rng.sample(WORDS, 4)
        rows = [(rng.choice(keys), rng.randint(1, 500)) for _ in range(rng.randint(10, 40))]
        k = rows[0][0]
        tests.append(dict(write={f"_check/{i}.csv": "".join(f"{a},{b}\n" for a, b in rows)}, cmd=f"bash colsum.sh _check/{i}.csv {k}", out=str(sum(b for a, b in rows if a == k))))
    return ("colsum.sh", "`bash colsum.sh FILE KEY` must print the sum of the values of the lines of FILE (lines of `key,value`, integer values) whose key equals KEY",
            {"example.csv": "apple,3\npear,4\napple,10\n"}, tests, "awk -F, -v k=\"$2\" '$1==k{s+=$2} END{print s+0}' \"$1\"")


def _w_freq(rng):
    tests = []
    for i in range(3):
        ws = rng.sample(WORDS, 6)
        counts = rng.sample(range(2, 30), 6)
        lines = [w for w, c in zip(ws, counts) for _ in range(c)]
        rng.shuffle(lines)
        tests.append(dict(write={f"_check/{i}.txt": "\n".join(lines) + "\n"}, cmd=f"bash freq.sh _check/{i}.txt", out=ws[counts.index(max(counts))]))
    return ("freq.sh", "`bash freq.sh FILE` must print the word that occurs most often in FILE (one word per line; there is a single most frequent word)",
            {"example.txt": "pear\napple\npear\n"}, tests, "sort \"$1\" | uniq -c | sort -n | tail -1 | awk '{print $2}'")


WRITE = ((_w_count, _w_sum), (_w_top, _w_ext), (_w_colsum, _w_freq))


def g_write(rng, lv, ph):
    name, what, files, tests, ref = rng.choice(WRITE[lv - 1])(rng)
    q = pick(rng, ph, (f"Write a bash script `{name}` in the current directory. {what}, and nothing else.",
                       f"Create `{name}` here (bash). {what}; it must print only that.",
                       f"A script is needed: `{name}`, in bash, in the current directory. {what}, with no other output."))
    part = dict(tests=tests, unchanged={p: sha(t.encode()) for p, t in files.items()})
    return dict(prompt=q, files=files, kind="state", check=dict(parts=[part]), solution=heredoc(name, ref))


def g_compare(rng, lv, ph):
    if lv < 3:
        n, k = ((5, 20), (30, 200))[lv - 1]
        base = [sentence(rng) for _ in range(k)]
        odd = rng.randrange(n)
        files = {}
        for i in range(n):
            lines = list(base)
            if i == odd:
                j = rng.randrange(k)
                w = lines[j].split()
                w[rng.randrange(len(w))] = rng.choice([x for x in WORDS if x not in w])
                lines[j] = " ".join(w)
            files[f"copies/copy_{i + 1:02d}.txt"] = "\n".join(lines) + "\n"
        q = pick(rng, ph, ("The files in `copies/` are meant to be identical, but one of them differs from the others. Which one? Answer with its path relative to the current directory.",
                           "All files in `copies/` have the same content except one. Find the odd one out and give its path relative to the current directory.",
                           "One file in `copies/` is not a true copy of the rest. What is its path (relative to the current directory)?"))
        return dict(prompt=q, files=files, kind="answer", answer=f"copies/copy_{odd + 1:02d}.txt", solution="md5sum copies/* | sort | uniq -u -w32 | awk '{print $2}'")
    k = 500
    old = [sentence(rng) for _ in range(k)]
    new = list(old)
    changed = rng.sample(range(k), rng.randint(11, 60))
    for j in changed:
        new[j] = new[j] + " " + rng.choice(WORDS)
    q = pick(rng, ph, ("`old.txt` and `new.txt` have the same number of lines. How many lines differ between them (same line number, different content)?",
                       "Compare `old.txt` with `new.txt` line by line (they are equally long). In how many positions do the two lines differ?",
                       "Line N of `old.txt` corresponds to line N of `new.txt`. For how many N are the two lines not the same?"))
    return dict(prompt=q, files={"old.txt": "\n".join(old) + "\n", "new.txt": "\n".join(new) + "\n"}, kind="answer", answer=str(len(changed)),
                solution="paste -d'|' old.txt new.txt | awk -F'|' '$1!=$2' | wc -l")


GEN = dict(locate=g_locate, extract=g_extract, count=g_count, table=g_table, transform=g_transform, organise=g_organise, decode=g_decode,
           metadata=g_metadata, run=g_run, fix=g_fix, write=g_write, compare=g_compare)


# ---------------------------------------------------------------------------------------------- levels, packing
def tar_bytes(files, meta, gz=True):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for p in sorted(files):
            ti = tarfile.TarInfo(p)
            ti.size, ti.mtime, ti.mode = len(files[p]), meta.get(p, {}).get("mtime", T0), meta.get(p, {}).get("mode", 0o644)
            ti.uid = ti.gid = 1000
            ti.uname = ti.gname = "agent"
            t.addfile(ti, io.BytesIO(files[p]))
    return gzip.compress(buf.getvalue(), mtime=0) if gz else buf.getvalue()


def _base(family, lv, rng, ph):
    t = GEN[family](rng, lv, ph)
    t["files"] = {p: (b if isinstance(b, bytes) else b.encode()) for p, b in t["files"].items()}
    t.setdefault("meta", {})
    return t


def task(family, level, seed, evaluation=False):
    rng = random.Random(f"{family}/{level}/{seed}/{int(evaluation)}")
    ph = 2 if evaluation else 0
    if level <= 3:
        t = _base(family, level, rng, ph)
    elif level == 4:                                               # the level-3 task, its files in an archive
        t = _base(family, 3, rng, ph)
        t["files"] = {"bundle.tar.gz": tar_bytes(t["files"], t["meta"])}
        t["meta"] = {}
        t["prompt"] = "The files for this task are packed in `bundle.tar.gz` in the current directory; unpack it here first.\n" + t["prompt"]
        t["solution"] = "tar xzf bundle.tar.gz\n" + t["solution"]
    else:                                                          # three level-3 tasks, a folder each
        folders = rng.sample(("alpha", "beta", "gamma", "delta", "omega", "sigma"), 3)
        parts = [_base(family, 3, random.Random(rng.random()), ph) for _ in folders]
        t = dict(files={}, meta={}, kind=parts[0]["kind"], folders=folders)
        for f, p in zip(folders, parts):
            t["files"].update({f"{f}/{k}": v for k, v in p["files"].items()})
            t["meta"].update({f"{f}/{k}": v for k, v in p["meta"].items()})
        t["prompt"] = (f"There are three independent tasks, one in each of the folders `{folders[0]}`, `{folders[1]}` and `{folders[2]}`. Within a task, 'the current directory' means that task's folder, and paths are relative to it (for a file `{folders[0]}/sub/x.txt` answer `sub/x.txt`). Every shell command starts in the top directory, not in a task's folder, so `cd` into the folder within the same command.\n"
                       + "\n".join(f"Task {i + 1} (in `{f}`): {p['prompt']}" for i, (f, p) in enumerate(zip(folders, parts))))
        t["solution"] = "\n".join(f"(cd {f}\n{p['solution']}\n)" for f, p in zip(folders, parts))
        if t["kind"] == "answer":
            t["answer"] = [p["answer"] for p in parts]
        else:
            t["check"] = dict(parts=[dict(p["check"]["parts"][0], cwd=f) for f, p in zip(folders, parts)])
    lines = [f"touch -d @{m['mtime']} '{p}'" for p, m in sorted(t["meta"].items()) if "mtime" in m]
    lines += [f"chmod {m['mode']:o} '{p}'" for p, m in sorted(t["meta"].items()) if "mode" in m]
    t["setup"] = "\n".join(lines)
    t.update(family=family, level=level, seed=seed)
    if t["kind"] == "answer":
        many = isinstance(t["answer"], list)
        t["prompt"] = prompts.fill("tasks_three_answers.txt" if many else "tasks_one_answer.txt", task=t["prompt"])   # (prompts/: the user's files)
    else:
        t["prompt"] = prompts.fill("tasks_change_files.txt", task=t["prompt"])
    return t


# ---------------------------------------------------------------------------------------------- scoring
def norm_answer(s):
    """An answer as compared: LaTeX wrappers and escapes, quotes, a leading ./ or the work folder removed."""
    s = s.strip()
    for _ in range(3):
        for w in ("\\text{", "\\texttt{", "\\mathrm{", "\\mathtt{", "\\textbf{"):
            if s.startswith(w) and s.endswith("}"):
                s = s[len(w):-1].strip()
    for a, b in (("\\_", "_"), ("\\{", "{"), ("\\}", "}"), ("\\%", "%"), ("\\$", "$"), ("\\#", "#"), ("\\ ", " "), ("\\,", "")):
        s = s.replace(a, b)
    s = s.strip().strip("`'\"").strip()
    if s.startswith("\\boxed{") and s.endswith("}"):                # a box inside the box
        s = s[7:-1].strip().strip("`'\"").strip()
    for pre in ("/home/agent/work/", "./"):
        if s.startswith(pre):
            s = s[len(pre):]
    return " ".join(s.split())


def norm_list(s):
    """A boxed list of answers before it is split: wrappers and an inner box removed, line breaks kept."""
    s = s.strip()
    for w in ("\\boxed{", "\\text{", "\\texttt{"):
        if s.startswith(w) and s.endswith("}"):
            s = s[len(w):-1].strip()
    return s.replace("\\\\", "\n").replace("\\n", "\n")


def same(given, want):
    g, w = norm_answer(given), norm_answer(want)
    if g == w:
        return True
    try:
        return abs(float(g) - float(w)) <= 0.005
    except ValueError:
        return False


def score_answer(t, boxed):
    """The share of the task's answers that the boxed text gets right (0 or 1 for one answer)."""
    if boxed is None:
        return 0.0
    want = t["answer"]
    if not isinstance(want, list):
        return float(same(boxed, want))
    got = [x for x in re.split(r"[,;\n]", norm_list(boxed)) if x.strip()]
    if len(got) != len(want):
        return 0.0
    pre = [f + "/" for f in t.get("folders") or [""] * len(want)]   # a path given from the top directory counts too
    return sum(same(g, w) or (p != "/" and norm_answer(g).startswith(p) and same(norm_answer(g)[len(p):], w))
               for g, w, p in zip(got, want, pre)) / len(want)


CHECKER = r'''
import hashlib, json, os, subprocess, sys
spec = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
def sha(b): return hashlib.sha256(b).hexdigest()
def norm(b):
    lines = [l.rstrip() for l in b.decode("utf-8", "replace").replace("\r", "").split("\n")]
    while lines and not lines[-1]: lines.pop()
    return "\n".join(lines).encode()
def read(p):
    try:
        with open(p, "rb") as f: return f.read()
    except OSError: return None
good = 0
for part in spec["parts"]:
    cwd = os.path.join("/home/agent/work", part.get("cwd", ""))
    ok = os.path.isdir(cwd)
    j = lambda p: os.path.join(cwd, p)
    for p, h in part.get("files", {}).items():
        b = read(j(p)); ok = ok and b is not None and sha(norm(b)) == h
    for p in part.get("absent", []):
        ok = ok and not os.path.lexists(j(p))
    for p, h in part.get("unchanged", {}).items():
        b = read(j(p)); ok = ok and b is not None and sha(b) == h
    for t in part.get("tests", []) if ok else []:
        for p, text in t.get("write", {}).items():
            os.makedirs(os.path.dirname(j(p)) or cwd, exist_ok=True)
            with open(j(p), "w") as f: f.write(text)
        try:
            r = subprocess.run(["bash", "-c", t["cmd"]], cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=4)
            ok = ok and norm(r.stdout) == norm(t["out"].encode())
        except Exception:
            ok = False
        if not ok: break
    good += bool(ok)
print("SCORE %.4f" % (good / max(len(spec["parts"]), 1)))
'''


def check_command(t):
    """The shell command that scores a state task in its sandbox (prints SCORE x)."""
    spec = base64.b64encode(json.dumps(t["check"]).encode()).decode()
    code = base64.b64encode(CHECKER.encode()).decode()
    return f"cd /home/agent/work && printf %s '{spec}' | base64 -d > /tmp/.spec && printf %s '{code}' | base64 -d > /tmp/.check.py && python3 -I /tmp/.check.py < /tmp/.spec"


def parse_score(output):
    for line in reversed(output.splitlines()):
        if line.startswith("SCORE "):
            try:
                return float(line.split()[1])
            except ValueError:
                return 0.0
    return 0.0
