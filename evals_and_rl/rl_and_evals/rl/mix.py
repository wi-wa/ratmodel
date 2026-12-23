"""Environments by name, and several of them in one run.

  make(names, a)   names: "calc,tasks,lwbench" (any of math, calc, shell, tasks, lwbench); a: the trainer's arguments
                   -> Mix, which is what the trainer talks to, also for a single environment.

A step's problems are split evenly over the environments (126 problems, 3 environments: 42 each); every problem
carries "env", the name of its environment, and Mix passes each call on to it. The test set is every environment's
test set.

Thinking effort (Mix(efforts=[..words..])): the training problems of each environment go round the words in turn
(crossed with calc's must-use / may-use halves); the word follows " think" wherever a turn of the model is opened:
"...<end_of_turn>\n think low <assistant><think>". What the effort means for the reward is the trainer's business.
"""
import hashlib, os
from rl.env import Env, MathEnv, CalcEnv, ShellEnv, TaskEnv, ChatEnv


class LWEnv(Env):
    """lesswrongbench (rl/lwbench.py, from ratmodel/evals_and_rl/lesswrongbench/lwbench_env.py, see its SPEC.md): single turn, no tools.
    Split: the documents are put in the order of a hash of their id and the questions of the first ones, n_test
    questions, are the test set; no document has questions on both sides."""
    name = "lwbench"

    def __init__(self, path, n_test=500):
        from rl import lwbench
        self.L, self.env, self.path, self.n_test = lwbench, lwbench.LWBenchEnv(), path, n_test
        self.reset(first=True)

    def prompt(self, problem):
        return self.env.prompt(problem)

    def reward(self, problem, text, ended, key=None):
        return self.env.reward(problem, text, ended)

    def after_step(self, probs, reward, update=True):
        """Reward by the kind of question (knowledge: recall of the source; reasoning; passage: an excerpt is given)."""
        by = {}
        for p, r in zip(probs, reward.mean(1)):
            by.setdefault(p.get("kind") or "other", []).append(float(r))
        return dict(kind_reward={k: sum(v) / len(v) for k, v in by.items()})

    def load(self):
        qs = self.L.load(self.path)
        for q in qs:
            q["problem"] = self.L.body(q)
            q["answer"] = "ABCDEFGHIJKL"[q["correct"]] + ". " + q["answer"] if q["options"] else q["answer"]
        h = lambda d: hashlib.sha1(d.encode()).hexdigest()
        held, n = set(), 0
        by = {}
        for q in qs:
            by[q["doc_id"]] = by.get(q["doc_id"], 0) + 1
        for d in sorted(by, key=h):
            if n >= self.n_test:
                break
            held.add(d); n += by[d]
        return [q for q in qs if q["doc_id"] not in held], [q for q in qs if q["doc_id"] in held][:self.n_test]


def _qa(name, D, n_test):
    from rl import evals                                           # (evaluation-only benchmarks: rl/evals.py)
    return evals.QAEnv(name, os.path.join(D, "evals", name + ".jsonl"), n_test) if name in evals.KINDS else None


def make(names, a):
    D = a.data
    math = dict(train=os.path.join(D, "math_train.jsonl"), test=os.path.join(D, "math500.jsonl"), n_test=a.eval_problems)
    shell = dict(hint=a.hint, timeout=a.shell_timeout, max_chars=a.shell_chars, warm=min(a.slots, a.prompts * a.n))
    envs = []
    for name in names.split(","):
        envs.append(MathEnv(**math) if name == "math" else
                    CalcEnv(a.tool_def, a.hint, must_half=a.must_half, **math) if name == "calc" else
                    ShellEnv(must_half=a.must_half, **shell, **math) if name == "shell" else
                    TaskEnv(level=a.level, eval_per=a.eval_per, curriculum=a.curriculum, **shell) if name == "tasks" else
                    ChatEnv(level=a.level, eval_per=a.eval_per, curriculum=a.curriculum, **dict(shell, warm=min(shell["warm"], 256))) if name == "chat" else
                    LWEnv(a.lwbench, n_test=a.eval_problems) if name == "lwbench" else
                    _qa(name, D, a.eval_problems))
        assert envs[-1] is not None, f"no environment {name!r}"
    return Mix(envs, efforts=list(a.efforts))


OPEN = "\n think <assistant><think>"                            # how every environment opens a turn of the model


def with_effort(text, problem):
    e = problem.get("effort")
    if e and text.endswith(OPEN):
        return text[:-len(OPEN)] + f"\n think {e} <assistant><think>"
    return text


class Reopen:
    """A turn's tool results (Ready, Pending) with the problem's effort word where the next turn is opened."""
    def __init__(self, pend, problem):
        self.pend, self.problem = pend, problem

    def ready(self):
        t = self.pend.ready()
        return None if t is None else with_effort(t, self.problem)

    @property
    def n_ok(self):
        return self.pend.n_ok


class Mix(Env):
    def __init__(self, envs, efforts=()):
        self.efforts = list(efforts)                               # the effort words, e.g. low, medium, high, max ([]: none)
        self.envs = {e.name: e for e in envs}
        self.names = list(self.envs)
        self.tools = any(e.tools for e in envs)
        self.owner = {}

    def of(self, problem):
        return self.envs[problem["env"]]

    def prompt(self, problem):
        return with_effort(self.of(problem).prompt(problem), problem)

    def turn_end(self, problem, text, key=None):
        e = self.of(problem)
        if not e.tools:
            return None
        e.eff = problem.get("effort")
        self.owner[key] = e
        pend = e.turn_end(problem, text, key)
        return None if pend is None else Reopen(pend, problem)

    def close(self, key):
        e = self.owner.pop(key, None)
        if e is not None:
            e.close(key)

    def answer(self, text):
        return Env.answer(self, text)

    def formatted(self, problem, text):
        """Has the reply the form its environment asks for (a \\boxed answer; chat: a visible reply)?"""
        e = self.of(problem)
        return (e.answer(text) if getattr(e, "every_turn", False) else Env.answer(self, text)) is not None

    def reward(self, problem, text, ended, key=None):
        return self.of(problem).reward(problem, text, ended, key)

    def reset(self, first=False):
        self.owner = {}
        for e in self.envs.values():
            e.reset()

    def collect(self):
        for e in self.envs.values():
            e.collect()

    def setup(self, encode, max_prompt):
        for e in self.envs.values():
            e.setup(encode, max_prompt)

    def share(self, k):
        """How many of a step's k problems each environment gets."""
        n = len(self.names)
        return {name: k // n + (i < k % n) for i, name in enumerate(self.names)}

    def train_problems(self, step, k, seed=0):
        out = []                                                   # (the // 12: a task family meets every effort within a step)
        for name, kk in self.share(k).items():
            for i, p in enumerate(self.envs[name].train_problems(step, kk, seed)):
                out.append(dict(p, env=name, **({"effort": self.efforts[(i + step + (i + step) // 12) % len(self.efforts)]} if self.efforts else {})))
        return out

    def test_problems(self):
        eff = {"effort": self.test_effort} if getattr(self, "test_effort", None) else {}    # (--eval_effort: the word the test problems get)
        return [dict(p, env=name, **eff) for name, e in self.envs.items() for p in e.test_problems()]
