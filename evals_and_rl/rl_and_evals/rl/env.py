"""Environments for RL: what a rollout is asked, what happens when the model ends a turn, and its reward.

An environment without tools ends a rollout at the first end of turn. One with tools returns from turn_end the text
that goes into the context next (the tool's result and whatever opens the model's next turn); the sampler feeds it
and samples on (rl/sampler2.py generate(turn_end=)); fed tokens carry no gradient.

Every environment has the same interface (Env) and the same kind of split: train_problems(step, k, seed) gives a step's
problems, test_problems() a fixed held-out set that training never draws from. rl/mix.py builds them by name and
mixes several in one run.
"""
import json, re
from rl import prompts
import numpy as np


class Ready:
    """A turn's tool results. ready() -> None while they are on their way, then the text to feed; n_ok: calls that worked."""
    def __init__(self, text, n_ok=0):
        self.text, self.n_ok = text, n_ok

    def ready(self):
        return self.text


class Env:
    name = "env"
    tools = False                                # True: turn_end is asked at every end of turn
    defs = ""                                    # tools: the tool definitions at the head of the prompt
    must_half = False                            # tools: the first half of a step's problems are told they must use the tool
    train_path = test_path = None
    n_test = 500
    COUNTS = ("n_calls", "n_ok", "n_bad_json", "n_error", "n_timeout")

    # ---- a rollout
    def prompt(self, problem):
        """The text the rollout starts from (chat template included)."""
        raise NotImplementedError

    def turn_end(self, problem, text, key=None):
        """text: the turn that just ended; key: the rollout. None: the rollout is over; else an object with ready()
        (Ready, Pending): the text that goes in next, when it is there."""
        return None

    def close(self, key):
        """The rollout `key` is over."""

    def answer(self, text):
        """The answer the reply gives (what a formatted reply has), or None."""
        if "</think>" not in text:
            return None
        return last_boxed(text.split("</think>", 1)[1])

    def reward(self, problem, text, ended, key=None):
        """text: the last turn from its </think>; ended: by an end of turn (not cut at the token limit)."""
        raise NotImplementedError

    # ---- a batch of rollouts
    def reset(self, first=False):
        """Before a batch of rollouts."""
        for c in self.COUNTS:
            setattr(self, c, 0)
        self.by_eff, self.eff = {}, None                           # the same counts by the effort word of the rollout's problem

    def bump(self, name, v=1, eff=0):
        """Adds to a tool count and to the count of the effort (eff, or the one Mix.turn_end set for the turn being read)."""
        setattr(self, name, getattr(self, name, 0) + int(v))
        d = self.by_eff.setdefault((self.eff if eff == 0 else eff) or "", dict.fromkeys(self.COUNTS, 0))
        d[name] += int(v)

    def collect(self):
        """After the batch is sampled, before the rewards are read."""

    def counts(self):
        return {c[2:]: getattr(self, c, 0) for c in self.COUNTS}

    # ---- the split
    def load(self):
        """-> (training problems, test problems): dicts with at least "problem" and "answer" (texts, for the log)."""
        rd = lambda path: [json.loads(l) for l in open(path)] if path else []
        return rd(self.train_path), rd(self.test_path)[:self.n_test]

    def setup(self, encode, max_prompt):
        """Loads the split; problems whose prompt is longer than max_prompt tokens are left out."""
        fits = lambda p: len(encode(self.prompt(dict(p, must=True) if self.must_half else p))) <= max_prompt
        tr, te = self.load()
        self.train, self.test = [p for p in tr if fits(p)], [p for p in te if fits(p)]

    def train_problems(self, step, k, seed=0):
        """The k problems of a step: passes over the training set, each in its own random order."""
        per = len(self.train) // k
        perm = np.random.default_rng([seed, step // per]).permutation(len(self.train))
        out = [dict(self.train[i]) for i in perm[(step % per) * k:(step % per + 1) * k]]
        if self.must_half:
            for i, p in enumerate(out):
                p["must"] = i < k // 2
        return out

    def test_problems(self):
        """The held-out problems (tools with must_half: in the "may use the tool" mode)."""
        return [dict(p, must=False) if self.must_half else dict(p) for p in self.test]

    def describe(self):
        return f"{len(self.train)} training problems, {len(self.test)} test problems"

    # ---- per step
    def after_step(self, probs, reward, update=True):
        """probs: the step's problems of this environment, reward [problems, n]. -> more for the log."""
        return {}

    def load_state(self, rec):
        """--resume: rec = what this environment logged at the last step done."""


# ---------------------------------------------------------------- MATH (Hendrycks et al.): answers in \boxed{}
def last_boxed(s):
    """The contents of the last \\boxed{...} (or \\fbox{...}) of s, or None."""
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0 or s[i:j].strip() not in ("\\boxed", "\\fbox"):
        if s.startswith("\\boxed ", i):                       # "\boxed 5"
            return s[i + 7:].split("$")[0].strip()
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def _fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        out += "\\frac"
        if p[:1] == "{" or len(p) < 2:
            out += p
            continue
        a, b = p[0], p[1]
        out += "{" + a + "}" + (b if b == "{" else "{" + b + "}") + p[2:]
    return out


def _fix_sqrt(s):
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def _fix_slash(s):
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return "\\frac{%s}{%s}" % m.groups() if m else s


def normalize(s):
    """The usual normalisation of a MATH answer string (as in the benchmark's reference grader)."""
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = re.sub(r"\\[,;: ]", "", s)                             # LaTeX spacing
    m = re.fullmatch(r"\s*[a-zA-Z]\s*(>=|<=|>|<|\\geq?|\\leq?)\s*(-?[\d./]+|-?\\frac\{\d+\}\{\d+\})\s*", s)
    if m:                                                      # "x > 4" -> the interval
        op, v = m.group(1), m.group(2)
        s = {">": "(%s,\\infty)", ">=": "[%s,\\infty)", "\\ge": "[%s,\\infty)", "\\geq": "[%s,\\infty)",
             "<": "(-\\infty,%s)", "<=": "(-\\infty,%s]", "\\le": "(-\\infty,%s]", "\\leq": "(-\\infty,%s]"}[op] % v
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mbox|textbf|mathrm|mathbf)\{\s*([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:                # "x = 5"
        s = s.split("=", 1)[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_slash(s)
    s = re.sub(r"(\d),(\d\d\d)(?!\d)", r"\1\2", s)             # 1,000 -> 1000
    return s.rstrip(".")


def math_equal(pred, gold):
    if pred is None or gold is None:
        return False
    try:
        return normalize(pred) == normalize(gold)
    except Exception:
        return pred == gold


class MathEnv(Env):
    """A problem {problem, answer}: reward 1 if the reply (after </think>) ends its turn and its last \\boxed{} equals
    the answer after normalisation, else 0."""
    name = "math"
    SUFFIX = "\n\nGive the final answer as \\boxed{answer}."

    def __init__(self, train=None, test=None, n_test=500):
        self.train_path, self.test_path, self.n_test = train, test, n_test
        self.reset(first=True)

    def prompt(self, problem):
        return f"<user>{problem['problem']}{self.SUFFIX}<end_of_turn>\n think <assistant><think>"

    def reward(self, problem, text, ended, key=None):
        return float(ended and math_equal(self.answer(text), problem["answer"]))


# ---------------------------------------------------------------- a calculator tool
import ast, math, operator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod}
_FUN = dict(sqrt=math.sqrt, abs=abs, floor=math.floor, ceil=math.ceil, round=round, min=min, max=max, gcd=math.gcd, lcm=lambda a, b: a * b // math.gcd(a, b),
            log=math.log, ln=math.log, log2=math.log2, log10=math.log10, exp=math.exp, sin=math.sin, cos=math.cos, tan=math.tan,
            asin=math.asin, acos=math.acos, atan=math.atan, csc=lambda x: 1 / math.sin(x), sec=lambda x: 1 / math.cos(x),
            cot=lambda x: 1 / math.tan(x), binomial=math.comb, choose=math.comb, comb=math.comb, C=math.comb, perm=math.perm,
            factorial=lambda n: math.factorial(n) if n <= 2000 else (_ for _ in ()).throw(ValueError()))
_CONST = dict(pi=math.pi, e=math.e)


def _ev(n):
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return n.value
    if isinstance(n, ast.BinOp):
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow):
            if isinstance(a, int) and isinstance(b, int) and b >= 0 and (abs(a) <= 1 or b * max(abs(a).bit_length(), 1) <= 20000):
                return a ** b
            return float(a) ** float(b)
        return _BIN[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _ev(n.operand)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        return _FUN[n.func.id](*[_ev(x) for x in n.args])
    if isinstance(n, ast.Name):
        return _CONST[n.id]
    raise ValueError


_PREFIX = re.compile(r"\b(?:math|Math|np|numpy|sp|sympy)\.")


def calc(expr):
    """A numeric expression -> its value as a short string, or "error"."""
    try:
        if not isinstance(expr, str) or len(expr) > 200:
            return "error"
        e = expr.replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-").replace("\u221a", "sqrt").replace("\u03c0", "pi")
        e = _PREFIX.sub("", e).strip().rstrip("=").strip()
        v = _ev(ast.parse(e, mode="eval").body)
        if isinstance(v, complex):
            return "error"
        if isinstance(v, float):
            if v != v or v in (math.inf, -math.inf):
                return "error"
            if v == int(v) and abs(v) < 1e15:
                return str(int(v))
            return f"{v:.10g}"
        s = str(v)
        return s if len(s) <= 40 else f"{float(v):.10g}"
    except Exception:
        return "error"


class CalcEnv(MathEnv):
    """MATH with a calculator. The tool's definition stands first, as the training traces have theirs; a call is a
    <tool>{"name": "calc", "arguments": {"expr": ".."}}</tool> block after the reasoning of an assistant turn; its value
    comes back as <tool>value</tool> and the model's next turn (with reasoning) is opened. The reward reads the last turn."""
    name = "calc"
    tools = True
    DEFS = {
        "full": '[{"name": "calc", "description": "Evaluate a math expression", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}]',
        "short": '[{"name": "calc", "description": "Evaluate a math expression", "parameters": {"expr": "string"}}]',
        "tiny": '[{"name": "calc", "parameters": {"expr": "string"}}]',
    }
    CALL = re.compile(r"<tool>(.*?)</tool>", re.S)

    MUST = " You must use the calc tool, or your reward is -1."      # problem["must"] true
    MAY = " You may use the calc tool."                               # problem["must"] false ("must" absent: nothing is added)

    def __init__(self, variant="short", hint="", must_half=False, **split):
        self.defs, self.hint, self.must_half = self.DEFS[variant], hint, must_half
        super().__init__(**split)

    def prompt(self, problem):
        mode = "" if "must" not in problem else (self.MUST if problem["must"] else self.MAY)
        return f"<tool>{self.defs}</tool>\n<user>{problem['problem']}{self.SUFFIX}{self.hint}{mode}<end_of_turn>\n think <assistant><think>"

    def turn_end(self, problem, text, key=None):
        """text: the turn that just ended (from after its <think>)."""
        if "</think>" not in text:
            return None
        calls = self.CALL.findall(text.split("</think>", 1)[1])
        if not calls:
            return None
        out, ok = "", 0
        for c in calls[:4]:
            self.bump("n_calls", 1)
            try:
                j = json.loads(c)
                a = j["arguments"]
                expr = a if isinstance(a, str) else (a.get("expr") if "expr" in a else next(iter(a.values())))
                assert j["name"] == "calc"
            except Exception:
                self.bump("n_bad_json", 1)
                out += "\n<tool>error</tool>"
                continue
            r = calc(expr)
            self.bump("n_ok", r != "error")
            ok += r != "error"
            self.bump("n_error", r == "error")
            out += f"\n<tool>{r}</tool>"
        return Ready(out + "\n think <assistant><think>", ok)


SPECIAL = re.compile(r"<(/?(?:tool|think)|bos|user|assistant|end_of_turn)>")


class Pending:
    """The results of a turn's shell calls, on their way: ready() -> None, or the text to feed once all are there."""
    def __init__(self, env, parts):
        self.env, self.parts, self.n_ok = env, parts, 0          # parts: a string (a call that was not run) or a command's id
        self.eff = env.eff                                         # (the effort word of the rollout, for the counts by effort)

    def ready(self):
        env = self.env
        env.drain()
        if any(not isinstance(p, str) and p not in env.results for p in self.parts):
            return None
        out = ""
        for p in self.parts:
            if isinstance(p, str):
                out += f"\n<tool>{p}</tool>"
                continue
            o, code, st = env.results.pop(p)
            ok = st == "ok" and code == 0
            self.n_ok += ok
            env.bump("n_ok", ok, self.eff)
            env.bump("n_error", not ok, self.eff)
            env.bump("n_timeout", st == "timeout", self.eff)
            out += f"\n<tool>{env.clean(o)}</tool>"
        return out + "\n think <assistant><think>"


class ShellEnv(MathEnv):
    """MATH with a shell: the tool of the agentic training traces (same name, description and result format: the
    command's stdout and stderr, then "[exit code N]"), run in an isolated sandbox per rollout (rl/shell.py: no
    network, nothing of the host writable or, outside /usr, readable; files stay between the rollout's calls; python
    with numpy and sympy). A call: <tool>{"name": "shell", "arguments": {"command": ".."}}</tool> after the reasoning.
    turn_end returns at once with a Pending; the sampler lets the rollout wait for it without holding the others up.
    A problem may carry "files" ({path: text}, relative to /home/agent/work): written before its first command."""
    name = "shell"
    tools = True
    DEFS = ('[{"name": "shell", "description": "Run a bash command in the sandbox and return its combined stdout and stderr and exit code. '
            'Each call starts a new shell in /home/agent/work; files persist between calls. Very long output is truncated in the middle.", '
            '"parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer", '
            '"description": "Seconds before the command is killed (default %d)."}}, "required": ["command"]}}]')
    CALL = re.compile(r"<tool>(.*?)</tool>", re.S)
    MUST = " You must use the shell tool, or your reward is -1."
    MAY = " You may use the shell tool."

    def __init__(self, hint="", timeout=10, max_chars=1500, workers=4, warm=1024, pool=None, must_half=False, **split):
        from rl.shell import ShellPool
        self.timeout, self.max_chars, self.hint, self.must_half = timeout, max_chars, hint, must_half
        self.defs = prompts.fill("shell_tool.json", timeout=timeout)       # (prompts/: the user's files; DEFS = the text of 11 Dec)
        self.pool = pool or ShellPool(workers=workers, timeout=float(timeout), warm=warm)
        self.results = {}
        MathEnv.__init__(self, **split)

    def reset(self, first=False):
        Env.reset(self)
        if not first:
            self.pool.reset()                                      # every rollout's sandbox is cleaned for reuse
        self.results = {}

    def close(self, key):
        self.pool.close(key)

    def drain(self):
        self.results.update(self.pool.poll())

    def clean(self, o):
        """A command's output as the model gets it: cut in the middle if long; nothing in it reads as a special token."""
        o = o.replace("\r", "")
        m = self.max_chars
        if len(o) > m:
            o = o[:2 * m // 3] + f"\n[... {len(o) - m} characters truncated ...]\n" + o[-(m // 3):]
        return SPECIAL.sub(lambda x: "< " + x.group(1) + ">", o)

    def prompt(self, problem):
        if problem.get("must"):                                    # (old must-use half; off by default)
            return f"<tool>{self.defs}</tool>\n<user>{problem['problem']}{self.SUFFIX}{self.hint}{self.MUST}<end_of_turn>\n think <assistant><think>"
        return f"<tool>{self.defs}</tool>\n<user>{prompts.fill('shell_math.txt', problem=problem['problem'], hint=self.hint)}<end_of_turn>\n think <assistant><think>"

    def turn_end(self, problem, text, key=None):
        if "</think>" not in text:
            return None
        calls = self.CALL.findall(text.split("</think>", 1)[1])
        if not calls:
            return None
        parts = []
        for c in calls[:4]:
            self.bump("n_calls", 1)
            try:
                j = json.loads(c)
                a = j["arguments"]
                cmd = a if isinstance(a, str) else (a["command"] if "command" in a else next(iter(a.values())))
                assert j["name"] == "shell" and isinstance(cmd, str) and cmd.strip()
                t = a.get("timeout") if isinstance(a, dict) else None
                t = min(float(t), self.timeout) if isinstance(t, (int, float)) and t > 0 else self.timeout
            except Exception:
                self.bump("n_bad_json", 1)
                parts.append("error: the call must be {\"name\": \"shell\", \"arguments\": {\"command\": \"...\"}}")
                continue
            parts.append(self.pool.submit(key, cmd, timeout=t, **self.start(problem, key)))
        return Pending(self, parts)

    def start(self, problem, key):
        """What the key's sandbox starts with (asked at every command; the sandbox takes it at the first)."""
        return dict(files=problem.get("files"))


class TaskEnv(ShellEnv):
    """The procedural shell tasks of rl/tasks.py. A problem is {"task": tasks.task(..)}. Answer tasks are scored on the
    \\boxed{} of the last turn; state tasks by the task's checker, run in the rollout's sandbox when the rollout is
    over (close), before the sandbox is cleaned: collect() waits for those scores, reward() reads them. A rollout that
    never used the shell has no sandbox and scores 0 on a state task (doing nothing never passes).
    Split: training tasks are made per step (seeds from the run's seed and the step), the test set is eval_per tasks
    per family and level from seeds no step uses, in the phrasing kept for evaluation.
    Levels: every family has a current level; a step's tasks go round the families, 70% at the family's level and 15%
    each one below and one above; the level rises when the family's reward at it stays above 0.7 for 3 steps and falls
    when it stays below 0.05 for 3 steps."""
    name = "tasks"

    def __init__(self, level=1, eval_per=4, curriculum=None, **kw):
        from rl import tasks
        self.T, self.eval_per = tasks, eval_per
        c = {**dict(up=0.7, down=0.05, patience=3, at_level=0.7), **(curriculum or {})}   # (master_config.json "curriculum")
        self.up, self.down, self.patience, self.at_level = c["up"], c["down"], c["patience"], c["at_level"]
        self.cur = {f: level for f in tasks.FAMILIES}
        self.streak = {f: 0 for f in tasks.FAMILIES}               # steps in a row above 0.7 (positive) or below 0.05 (negative)
        super().__init__(**kw)

    def reset(self, first=False):
        super().reset(first)
        self.started, self.task_of, self.checks, self.scores = set(), {}, {}, {}

    def make(self, family, level, seed, evaluation=False):
        t = self.T.task(family, level, seed, evaluation)
        return dict(problem=t["prompt"], task=t, family=family, level=level,
                    answer=json.dumps(t["answer"]) if t["kind"] == "answer" else "(checked in the sandbox)")

    def setup(self, encode, max_prompt):
        T = self.T
        self.train = None
        self.test = [self.make(f, lv, 10 ** 6 + i, True) for f in T.FAMILIES for lv in T.LEVELS for i in range(self.eval_per)]

    def train_problems(self, step, k, seed=0):
        T = self.T
        rng = np.random.default_rng([seed, step, 7])
        out = []
        for i in range(k):
            f = T.FAMILIES[(i + step) % len(T.FAMILIES)]
            lv = int(np.clip(self.cur[f] + rng.choice([0, -1, 1], p=[self.at_level, (1 - self.at_level) / 2, (1 - self.at_level) / 2]), 1, len(T.LEVELS)))
            out.append(self.make(f, lv, seed * 10 ** 7 + step * 1000 + i))
        return out

    def test_problems(self):
        return [dict(p) for p in self.test]

    def describe(self):
        return f"{len(self.T.FAMILIES)} families x {len(self.T.LEVELS)} levels, made per step; {len(self.test)} test tasks"

    def after_step(self, probs, reward, update=True):
        """Reward per family and per family/level; the levels move (update)."""
        cur, streak = self.cur, self.streak
        by_f, by_fl = {}, {}
        for p, r in zip(probs, reward.mean(1)):
            by_f.setdefault(p["family"], []).append(float(r))
            by_fl.setdefault(f"{p['family']}/{p['level']}", []).append(float(r))
        for f in self.T.FAMILIES if update else ():
            at = by_fl.get(f"{f}/{cur[f]}")
            if not at:
                continue
            m = float(np.mean(at))
            streak[f] = max(streak[f], 0) + 1 if m > self.up else min(streak[f], 0) - 1 if m < self.down else 0
            if streak[f] >= self.patience and cur[f] < len(self.T.LEVELS):
                cur[f], streak[f] = cur[f] + 1, 0
            elif streak[f] <= -self.patience and cur[f] > 1:
                cur[f], streak[f] = cur[f] - 1, 0
        out = dict(family_reward={f: float(np.mean(v)) for f, v in by_f.items()}, level_reward={k: [float(np.mean(v)), len(v)] for k, v in by_fl.items()})
        if update:
            out.update(levels=dict(cur), streak=dict(streak), level_mean=float(np.mean(list(cur.values()))))
        return out

    def load_state(self, rec):
        if "levels" in rec:
            self.cur.update(rec["levels"]); self.streak.update(rec["streak"])

    def prompt(self, problem):
        return f"<tool>{self.defs}</tool>\n<user>{problem['task']['prompt']}{self.hint}<end_of_turn>\n think <assistant><think>"

    def start(self, problem, key):
        if key in self.started:
            return {}
        from rl import tasks
        self.started.add(key)
        t = self.task_of[key] = problem["task"]
        if "tar" not in problem:                                   # (once per problem: its rollouts share it)
            problem["tar"] = tasks.tar_bytes(t["files"], t["meta"])
        return dict(tar=problem["tar"])

    def close(self, key):
        t = self.task_of.pop(key, None)
        if t is not None and t["kind"] == "state":
            from rl import tasks
            self.checks[self.pool.submit(key, tasks.check_command(t), timeout=30.0)] = key
        self.pool.close(key)

    def collect(self, wait=120.0):
        """The checkers' scores (call after sampling)."""
        import time
        from rl import tasks
        t0 = time.monotonic()
        while True:
            self.drain()
            for i in [i for i in self.checks if i in self.results]:
                o, code, st = self.results.pop(i)
                self.scores[self.checks.pop(i)] = tasks.parse_score(o) if st == "ok" else 0.0
            if not self.checks or time.monotonic() - t0 > wait:
                break
            self.results.update(self.pool.poll(wait=0.05))
        self.n_unchecked = len(self.checks)

    def reward(self, problem, text, ended, key=None):
        from rl import tasks
        t = problem["task"]
        if not ended:
            return 0.0
        if t["kind"] == "answer":
            return tasks.score_answer(t, self.answer(text))
        return float(self.scores.get(key, 0.0))


class ChatEnv(ShellEnv):
    """Instruction-following conversations (rl/chat.py): several user turns, no \\boxed. Every turn of the model is
    read when it ends (every_turn): a shell call goes to the sandbox if the user turn needs the shell (else the turn is
    wrong); a reply is checked (content, requirements); wrong ends the conversation, right brings the next user turn.
    Reward: user turns answered right / user turns. Half of the conversations show the shell tool, a part of those
    come with files and questions about them. One level for all (1-5: more turns and requirements, standing rules);
    it rises and falls as the tasks' levels do. Test set: eval_per * 8 conversations per level in held-out wording."""
    name = "chat"
    every_turn = True                                              # (the trainer asks turn_end at every end of turn, tool call or not)
    MAX_ROUNDS = 4                                                 # shell rounds within one user turn

    def __init__(self, level=1, eval_per=4, curriculum=None, **kw):
        from rl import chat
        self.C, self.eval_per = chat, eval_per
        c = {**dict(up=0.7, down=0.05, patience=3, at_level=0.7), **(curriculum or {})}
        self.up, self.down, self.patience, self.at_level = c["up"], c["down"], c["patience"], c["at_level"]
        self.cur, self.streak = level, 0
        super().__init__(**kw)

    def reset(self, first=False):
        super().reset(first)
        self.st = {}                                               # rollout -> dict(k: user turn it is at, right, calls, rounds, over)
        self.fails, self.tried, self.passed = {}, {}, {}           # why turns were wrong; per family: turns tried / right

    def make(self, level, seed, evaluation=False):
        c = self.C.conversation(seed, level, evaluation)
        for extra in range(1, 6):                                  # (a conversation needs a turn, and a first message that fits the prompt)
            if c["turns"] and (self.encode is None or len(self.encode(self.prompt(c))) <= self.max_prompt):
                break
            c = self.C.conversation(seed + 7919 * extra, level, evaluation)
        return dict(c, problem=self.C.render(c), answer=self.C.render(c, True))

    def setup(self, encode, max_prompt):
        self.encode, self.max_prompt = encode, max_prompt
        self.train = None
        self.test = [self.make(lv, 10 ** 6 + i, True) for lv in self.C.LEVELS for i in range(8 * self.eval_per)]

    encode = None

    def train_problems(self, step, k, seed=0):
        rng = np.random.default_rng([seed, step, 13])
        out = []
        for i in range(k):
            lv = int(np.clip(self.cur + rng.choice([0, -1, 1], p=[self.at_level, (1 - self.at_level) / 2, (1 - self.at_level) / 2]), 1, len(self.C.LEVELS)))
            out.append(self.make(lv, seed * 10 ** 7 + step * 1000 + i))
        return out

    def test_problems(self):
        return [dict(p) for p in self.test]

    def describe(self):
        return f"conversations made per step, {len(self.C.LEVELS)} levels; {len(self.test)} test conversations"

    def user(self, text):
        return f"<user>{text}<end_of_turn>\n think <assistant><think>"

    def prompt(self, problem):
        return (f"<tool>{self.defs}</tool>\n" if problem["tool"] else "") + self.user(problem["turns"][0]["user"])

    def answer(self, text):
        """The visible reply of a turn (after </think>, without the end of turn), or None."""
        if "</think>" not in text:
            return None
        return text.split("</think>", 1)[1].replace("<end_of_turn>", "").strip() or None

    def turn_end(self, problem, text, key=None):
        s = self.st.setdefault(key, dict(k=0, right=0, calls=0, rounds=0, called=False))
        turns = problem["turns"]
        turn = turns[s["k"]]
        fam = turn["family"]
        reply = self.answer(text)
        calls = self.CALL.findall(text.split("</think>", 1)[1]) if "</think>" in text else []
        why = None
        if calls:
            s["called"] = True
            if not (problem["tool"] and turn["tool"]):
                why = ["tool"]                                      # (nobody asked for anything the shell is needed for)
            elif s["rounds"] >= self.MAX_ROUNDS:
                why = ["tool_rounds"]
            else:
                s["rounds"] += 1
                s["calls"] += len(calls)
                return ShellEnv.turn_end(self, problem, text, key)   # the results, then the model goes on with this user turn
        if why is None:
            ok, why = (False, ["no_reply"]) if reply is None else self.C.check_turn(turn, reply, s["calls"])
        self.tried[fam] = self.tried.get(fam, 0) + 1
        for q in turn["reqs"]:
            self.tried["req:" + q["name"]] = self.tried.get("req:" + q["name"], 0) + 1
            self.passed["req:" + q["name"]] = self.passed.get("req:" + q["name"], 0) + ("req:" + q["name"] not in why)
        if why:
            for w in why:
                self.fails[w] = self.fails.get(w, 0) + 1
            return None
        self.passed[fam] = self.passed.get(fam, 0) + 1
        s["right"] += 1
        s["k"] += 1
        s["calls"] = s["rounds"] = 0
        if s["k"] >= len(turns):
            return None
        return Ready("\n" + self.user(turns[s["k"]]["user"]))

    def called(self, key):
        return self.st.get(key, {}).get("called", False)

    def reward(self, problem, text, ended, key=None):
        return self.st.get(key, {}).get("right", 0) / max(1, len(problem["turns"]))

    def after_step(self, probs, reward, update=True):
        at = [float(r) for p, r in zip(probs, reward.mean(1)) if p["level"] == self.cur]
        by_l = {}
        for p, r in zip(probs, reward.mean(1)):
            by_l.setdefault(str(p["level"]), []).append(float(r))
        if update and at:
            m = float(np.mean(at))
            self.streak = max(self.streak, 0) + 1 if m > self.up else min(self.streak, 0) - 1 if m < self.down else 0
            if self.streak >= self.patience and self.cur < len(self.C.LEVELS):
                self.cur, self.streak = self.cur + 1, 0
            elif self.streak <= -self.patience and self.cur > 1:
                self.cur, self.streak = self.cur - 1, 0
        n_turns = sum(v for k, v in self.tried.items() if not k.startswith("req:"))
        out = dict(level_reward={k: [float(np.mean(v)), len(v)] for k, v in by_l.items()},
                   turns_right=float(np.mean([r * len(p["turns"]) for p, rr in zip(probs, reward) for r in rr])) if len(probs) else 0.0,
                   turns_total=float(np.mean([len(p["turns"]) for p in probs])) if len(probs) else 0.0,
                   wrong={k: v / max(1, n_turns) for k, v in sorted(self.fails.items())},          # share of the turns checked, by reason
                   family_right={k: self.passed.get(k, 0) / v for k, v in sorted(self.tried.items()) if not k.startswith("req:")},
                   req_right={k[4:]: self.passed.get(k, 0) / v for k, v in sorted(self.tried.items()) if k.startswith("req:")})
        if update:
            out.update(chat_level=self.cur, chat_streak=self.streak, level_mean=float(self.cur))
        return out

    def load_state(self, rec):
        if "chat_level" in rec:
            self.cur, self.streak = rec["chat_level"], rec["chat_streak"]

    def start(self, problem, key):
        return dict(files=problem.get("files"))
