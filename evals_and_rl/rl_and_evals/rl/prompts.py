"""The texts the model is shown, as files the user edits: <code folder>/prompts/<name>. A file is read once, when first
asked for; newlines at its end are dropped (editors add one). {{name}} marks where the code puts something in.
used() = every file read so far (a run writes them to its config.json)."""
import os

DIR = os.environ.get("RL_PROMPTS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")   # (RL_PROMPTS: another folder, for a test)
_seen = {}


def get(name):
    if name not in _seen:
        with open(os.path.join(DIR, name), encoding="utf-8") as f:
            _seen[name] = f.read().rstrip("\n")
    return _seen[name]


def fill(name, **parts):
    """The file's text with every {{key}} replaced (one pass: a value that holds {{..}} is not filled again)."""
    import re
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(parts[m.group(1)]) if m.group(1) in parts else m.group(0), get(name))


def used():
    return dict(_seen)
