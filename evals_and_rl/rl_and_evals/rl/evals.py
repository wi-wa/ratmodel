"""Evaluation-only environments (no training split): benchmark questions from <data>/evals/<name>.jsonl (scripts/get_evals.py),
single turn, no tools, one grader per kind:
  math    {problem, answer}: MATH, \\boxed{} equal after normalisation (as MathEnv)
  number  {problem, answer}: GSM8K, the last number in the \\boxed{} equals the answer
  choice  {problem, options, answer (letter)}: MMLU, ARC: the letter in the \\boxed{}
  code    {problem (signature + docstring), test, entry_point}: HumanEval: the last code block of the answer, with the
          benchmark's tests, runs to exit code 0 in a sandbox (rl/shell.py)
Names: math_l1..math_l5, gsm8k, mmlu, arc, humaneval."""
import re
from rl.env import MathEnv, math_equal

KINDS = dict(gsm8k="number", mmlu="choice", arc="choice", humaneval="code", **{f"math_l{k}": "math" for k in range(1, 6)})
LETTERS = "ABCDEFGHIJKL"
END = dict(math="Give the final answer as \\boxed{answer}.", number="Give the final answer as \\boxed{answer}, with only the number in the box.",
           choice="Give the letter of the correct option as \\boxed{letter}.",
           code="Complete the function. Give the complete function in one ```python code block as your answer.")


def number(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*(?:/\d+)?", str(s).replace("\\!", "").replace("{,}", ""))
    if not m:
        return None
    x = m[-1].replace(",", "")
    try:
        return float(x.split("/")[0]) / float(x.split("/")[1]) if "/" in x else float(x)
    except (ValueError, ZeroDivisionError):
        return None


def code_of(text):
    """The last fenced code block of the answer (after </think>), or None."""
    m = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", text.split("</think>", 1)[-1], re.S)
    return m[-1] if m else None


class QAEnv(MathEnv):
    def __init__(self, name, path, n_test=512):
        self.name, self.kind, self.pool, self.n_run = name, KINDS[name], None, 0
        MathEnv.__init__(self, train=None, test=path, n_test=n_test)

    def body(self, p):
        if self.kind == "choice":
            return p["problem"] + "\n\n" + "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, p["options"])) + "\n\n" + END["choice"]
        if self.kind == "code":
            return END["code"] + "\n\n```python\n" + p["problem"].rstrip("\n") + "\n```"
        return p["problem"] + "\n\n" + END[self.kind]

    def prompt(self, problem):
        return f"<user>{self.body(problem)}<end_of_turn>\n think <assistant><think>"

    def answer(self, text):
        return code_of(text) if self.kind == "code" else MathEnv.answer(self, text)

    def reward(self, problem, text, ended, key=None):
        if not ended:
            return 0.0
        ans = self.answer(text)
        if ans is None:
            return 0.0
        if self.kind == "math":
            return float(math_equal(ans, problem["answer"]))
        if self.kind == "number":
            x, y = number(ans), number(problem["answer"])
            return float(x is not None and y is not None and abs(x - y) < 1e-6 * max(1.0, abs(y)))
        if self.kind == "choice":
            m = re.match(r"^\(?([A-La-l])\)?(?:[.):]|\s|$)", re.sub(r"\\text\{([^{}]*)\}", r"\1", str(ans)).strip())
            return float(bool(m) and m.group(1).upper() == problem["answer"])
        return self.run_code(problem, ans)

    def run_code(self, p, code):
        from rl.shell import ShellPool
        if self.pool is None:
            self.pool = ShellPool(workers=4, timeout=15.0)
        if not re.search(r"^\s*def\s+" + re.escape(p["entry_point"]) + r"\s*\(", code, re.M):
            code = p["problem"] + code                             # (only the body was given)
        prog = code + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n"
        self.n_run += 1
        key = f"code{self.n_run}"
        try:
            o, rc, st = self.pool.run(key, "python3 prog.py", timeout=15.0, files={"prog.py": prog})
        finally:
            self.pool.close(key)
        return float(st == "ok" and rc == 0)

    def describe(self):
        return f"{len(self.test)} test problems ({self.kind}), no training split"
