"""The private values the tracked code needs: Olivia's Slurm account and folders, birget's folders, the page host.
They are read from the environment or from scripts/local.env (git-ignored; KEY=VALUE lines, see README "Local values"),
never written in tracked files. Tracked text uses the placeholders $ACCOUNT, $PROJECT, $WORK, $BIRGET_DATA,
$BIRGET_ROOT and $PAGE_HOST; the variable behind $NAME is RATMODEL_NAME.

  get("PROJECT")            the value, or SystemExit naming the variable and the file
  expand("$WORK/x")         placeholders -> values (only those that occur are looked up)
  scrub(text)               values -> placeholders (for what is written into tracked files)
"""
import os, re

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local.env")
NAMES = ("ACCOUNT", "PROJECT", "WORK", "BIRGET_DATA", "BIRGET_ROOT", "PAGE_HOST")
_file = None


def _read():
    global _file
    if _file is None:
        _file = {}
        if os.path.exists(FILE):
            for line in open(FILE):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    _file[k.strip()] = v.strip()
    return _file


def get(name):
    var = "RATMODEL_" + name
    v = os.environ.get(var) or _read().get(var)
    if not v:
        raise SystemExit(f"{var} is not set (the value of ${name}): put {var}=<value> in {FILE} or the environment "
                         f"(README, \"Local values\")")
    return v


def expand(s):
    return re.sub(r"\$(" + "|".join(sorted(NAMES, key=len, reverse=True)) + r")\b", lambda m: get(m.group(1)), s)


def scrub(s):
    """Every known value -> its placeholder, the longest first (so $BIRGET_ROOT wins over $BIRGET_DATA, $PROJECT over
    $ACCOUNT); values that are not set are skipped."""
    vals = {}
    for n in NAMES:
        v = os.environ.get("RATMODEL_" + n) or _read().get("RATMODEL_" + n)
        if v:
            vals[n] = v
    for n, v in sorted(vals.items(), key=lambda kv: -len(kv[1])):
        s = s.replace(v, "$" + n)
    return s
