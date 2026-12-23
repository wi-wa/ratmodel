"""lwbench: an RL environment of 16,314 questions about rationalist and AI-safety writing (31 sources). See SPEC.md.

Single turn, no tools. The interface is rl_and_evals' rl/env.py Env: prompt(problem), turn_end(problem, text),
answer(text), reward(problem, text, ended). Standard library only.

  from lwbench_env import LWBenchEnv, load
  env, problems = LWBenchEnv(), load('data/lwbench.jsonl')
  env.prompt(problems[0])                       # '<user>...<end_of_turn>\n think <assistant><think>'
  env.reward(problems[0], '</think>\n \\boxed{B}', True)    # 1.0 or 0.0
"""
import json
import re
import unicodedata
from itertools import permutations

try:
    from rl.env import Env                     # inside rl_and_evals
except ImportError:
    Env = object

LETTERS = 'ABCDEFGHIJKL'
FREE_END = 'Give the final answer as \\boxed{answer}, with only the short answer (a number, name or term) in the box.'
MC_END = 'Give the letter of the correct option as \\boxed{letter}.'


def load(path):
    return [json.loads(l) for l in open(path, encoding='utf-8')]


def body(q):
    """The user message of a question (without the chat template)."""
    head = f'Here is an excerpt from "{q["title"]}" ({q["source_name"]}):\n\n{q["excerpt"]}\n\n' if q['kind'] == 'passage' else ''
    if q['options']:
        opts = '\n'.join(f'{L}. {o}' for L, o in zip(LETTERS, q['options']))
        return f'{head}{q["question"]}\n\n{opts}\n\n{MC_END}'
    return f'{head}{q["question"]}\n\n{FREE_END}'


def grade(q, ans):
    """Is ans (the contents of the box) correct for question q?"""
    if ans is None:
        return False
    if q['options']:
        return letter(ans) == LETTERS[q['correct']]
    return grade_free(ans, q)


class LWBenchEnv(Env):
    """Reward 1 if the rollout ends its turn and the last \\boxed{} after </think> is correct (grade), else 0."""
    tools = False

    def prompt(self, problem):
        return f'<user>{body(problem)}<end_of_turn>\n think <assistant><think>'

    def turn_end(self, problem, text):
        return None

    def answer(self, text):
        if '</think>' not in text:
            return None
        return last_boxed(text.split('</think>', 1)[1])

    def reward(self, problem, text, ended):
        try:
            return float(bool(ended) and grade(problem, self.answer(text)))
        except Exception:                      # a grader bug must never end a training run
            return 0.0


# ------------------------------------------------------------------ \boxed{} (as rl_and_evals rl/env.py)
def last_boxed(s):
    """The contents of the last \\boxed{...} (or \\fbox{...}) of s, or None."""
    i = max(s.rfind('\\boxed'), s.rfind('\\fbox'))
    if i < 0:
        return None
    j = s.find('{', i)
    if j < 0 or s[i:j].strip() not in ('\\boxed', '\\fbox'):
        if s.startswith('\\boxed ', i):
            return s[i + 7:].split('$')[0].strip()
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == '{':
            depth += 1
        elif s[k] == '}':
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


# ------------------------------------------------------------------ multiple choice
def letter(ans):
    """'B', 'b', '(B)', 'B.', 'B) text', 'B text' -> 'B'; anything else -> None."""
    m = re.match(r'^\(?([A-La-l])\)?(?:[.):]|\s|$)', str(ans).strip())
    return m.group(1).upper() if m else None


# ------------------------------------------------------------------ free answers
def norm_text(s):
    s = unicodedata.normalize('NFKC', str(s))
    s = s.replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('\u2013', '-').replace('\u2014', '-')
    return re.sub(r'\s+', ' ', s).strip().lower()


def tex(s):
    r"""Undo the LaTeX a model tends to put in a box: \text{..}, \frac{a}{b}, \times, ^{..}, \%, thin spaces, {,}."""
    s = str(s)
    for _ in range(3):
        s = re.sub(r'\\(?:text|mathrm|textbf|textit|mathbf|operatorname|boxed)\s*\{([^{}]*)\}', r'\1', s)
        s = re.sub(r'\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}', r'(\1)/(\2)', s)
    s = s.replace('\\%', '%').replace('{,}', ',').replace('\\left', '').replace('\\right', '')
    s = re.sub(r'\\[,;:! ]|~', ' ', s)
    s = re.sub(r'(?<=\d)\s*\*\s*(?=\d)', ' x ', s)
    s = re.sub(r'\\times|\\cdot|[\u00d7\u22c5\u00b7]', ' x ', s)
    s = re.sub(r'\\approx|\u2248|\\sim\b', ' ', s)
    s = re.sub(r'\^\s*\{\s*([-+]?\d+)\s*\}', r'^\1', s)
    s = re.sub(r'\((\d+(?:\.\d+)?)\)/\((\d+(?:\.\d+)?)\)', r'\1/\2', s)
    return s


def norm_answer(s):
    s = norm_text(tex(s))
    s = s.replace('$', '').replace('\\', '')
    s = re.sub(r"[\"'`*_]", '', s)
    s = re.sub(r'[^\w\s./%+:^-]', ' ', s)
    s = re.sub(r'^(the|a|an)\s+', '', s.strip())
    s = re.sub(r'[.:\s]+$', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def digits(s):
    return re.sub(r'(?<=\d),(?=\d{3}\b)', '', str(s))


WORD_NUM = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen '
                                       'fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
WORD_NUM.update({'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
                 'hundred': 100, 'a hundred': 100, 'one hundred': 100, 'a thousand': 1000, 'one thousand': 1000})
FRACTION = {'half': 2, 'halves': 2, 'third': 3, 'thirds': 3, 'quarter': 4, 'quarters': 4, 'fourth': 4, 'fourths': 4,
            'fifth': 5, 'fifths': 5, 'sixth': 6, 'sixths': 6, 'seventh': 7, 'sevenths': 7, 'eighth': 8, 'eighths': 8,
            'ninth': 9, 'ninths': 9, 'tenth': 10, 'tenths': 10}
SCALE = {'hundred': 1e2, 'thousand': 1e3, 'k': 1e3, 'million': 1e6, 'mn': 1e6, 'billion': 1e9, 'bn': 1e9, 'trillion': 1e12}
NUMEXPR = re.compile(
    r'(?<![\w.])(?:10\s*\^\s*(?P<p>[-+]?\d+)'
    r'|(?P<a>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*'
    r'(?:(?:x|\*)\s*10\s*\^\s*(?P<e1>[-+]?\d+)|e(?P<e2>[-+]?\d+)\b|(?P<op>/|:)\s*(?P<den>\d+(?:\.\d+)?)'
    r'|(?P<sc>hundred|thousand|million|billion|trillion|mn\b|bn\b|k\b))?)'
    r'\s*(?P<pct>%|percent\b|per cent\b)?')


def _num(m):
    try:
        return _num1(m)
    except (OverflowError, ValueError):        # 10^99999 and the like: not a number we compare
        return None


def _num1(m):
    if m.group('p') is not None:
        x = 10.0 ** int(m.group('p'))
    else:
        x = float(m.group('a'))
        if m.group('e1') is not None:
            x *= 10.0 ** int(m.group('e1'))
        elif m.group('e2') is not None:
            x *= 10.0 ** int(m.group('e2'))
        elif m.group('den') is not None:
            if not float(m.group('den')):
                return None
            x /= float(m.group('den'))
        elif m.group('sc'):
            x *= SCALE[m.group('sc')]
            return x, bool(m.group('pct')), SCALE[m.group('sc')]
    return x, bool(m.group('pct')), 1.0


def parse_number(s, whole):
    """(value, is_percent, scale) of the number in s. whole=True: s must be only a number plus a few unit words (a key);
    whole=False: the first number in s (an answer). Reads 2 x 10^10, 2e10, 9/4, 9:4, 20 billion, 10k, 15%, 'three'."""
    t = norm_answer(digits(s))
    w = re.match(r'^(' + '|'.join(sorted(WORD_NUM, key=len, reverse=True)) + r')\b(?P<rest>.*)$', t)
    if re.fullmatch(r'(?:a |one )?half', t):
        return 0.5, False, 1.0
    if w and (not whole or re.fullmatch(r'[a-z -]{0,25}', w.group('rest'))):
        x = float(WORD_NUM[w.group(1)])
        rest = w.group('rest').replace('-', ' ').strip()
        first = (rest.split() or [''])[0]
        sc = SCALE.get(first, 1.0)
        x *= sc
        if first in FRACTION:
            x /= FRACTION[first]               # "one quarter", "two thirds"
        return x, rest.startswith('percent'), sc
    if whole:
        m = NUMEXPR.match(t)
        if not m or not m.group(0).strip() or not re.fullmatch(r'\s*[a-z ]{0,25}', t[m.end():]):
            return None
        return _num(m)
    for m in NUMEXPR.finditer(t):
        if m.group(0).strip():
            return _num(m)
    return None


def as_number(s):
    r = parse_number(s, True)
    return r[0] if r else None


def numbers_match(ans, key, tol, unscaled=True):
    k, x = parse_number(key, True), parse_number(ans, False)
    if k is None or x is None:
        return False
    (kv, kp, ks), (xv, xp, xs) = k, x
    if not isinstance(tol, (int, float)):
        tol = 0 if float(kv).is_integer() else abs(kv) * 0.01
    cands = [xv]
    if unscaled and ks != 1.0 and xs == 1.0:
        cands.append(xv * ks)                  # key $18.9 billion, answer 18.9
    if kp and not xp and abs(xv) < 1:
        cands.append(xv * 100)                 # key 0.2%, answer 0.002
    if xp and not kp and abs(kv) < 1:
        cands.append(xv / 100)                 # key 0.25, answer 25%
    return any(abs(c - kv) <= tol + 1e-9 * max(1.0, abs(kv)) for c in cands)


GENERIC_TAIL = re.compile(r'\s+(phase|index|problem|effect|theory|principle|hypothesis|law|fallacy|bias|paradox|argument|'
                          r'model|method|framework|test|approach|scenario|strategy|technique|algorithm|heuristic|rule|'
                          r'criterion|dilemma|thesis|protocol|metric|score|function|concept|idea|process|mechanism)$')
LIST_SPLIT = re.compile(r'\s*(?:,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)')


def key_variants(q):
    keys = []
    for k in [q.get('answer') or ''] + list(q.get('aliases') or []):
        k = norm_answer(k)
        if not k:
            continue
        keys.append(k)
        short = GENERIC_TAIL.sub('', k)
        if short != k and len(short) >= 5:
            keys.append(short)                 # "hardening defenses phase" also accepts "hardening defenses"
    return list(dict.fromkeys(keys))


def _contains(k, a):
    return bool(re.search(r'(?<![\w.-])' + re.escape(k) + r'(?![\w-])', a))


def lists_match(na, keys):
    """Key 'Luke and Eliezer' accepts 'Eliezer and Luke' and 'Luke Muehlhauser and Eliezer Yudkowsky'."""
    ap = [x for x in LIST_SPLIT.split(na) if x]
    for k in keys:
        kp = [x for x in LIST_SPLIT.split(k) if x]
        if len(kp) < 2 or len(kp) != len(ap) or len(kp) > 5:
            continue
        if any(all(_contains(kx, ax) for kx, ax in zip(kp, perm)) for perm in permutations(ap)):
            return True
    return False


def grade_free(ans, q):
    """Correct if: equal to the key or an alias (also ignoring hyphens, or without a generic last word like 'phase');
    the same list of names in any order; a short answer (<= 8 words, no 'or' / ';' / '/' / comma list, no 'and' unless
    the key has one) containing the key or an alias as whole words (with or without its parenthetical asides); or, for
    a numeric key, the first number within the tolerance (2 x 10^10, \\times, 9/4 = 9:4, 20 billion, 0.002 = 0.2%)."""
    if ans is None:
        return False
    keys = key_variants(q)
    raw_keys = [unicodedata.normalize('NFKC', str(k)).strip().lower()
                for k in [q.get('answer') or ''] + list(q.get('aliases') or []) if k and not norm_answer(k)]
    if raw_keys and unicodedata.normalize('NFKC', str(ans)).strip().lower().strip('$ ') in raw_keys:
        return True                            # symbol-only keys like the empty set or infinity
    full = norm_answer(ans)
    na = norm_answer(re.sub(r'\([^()]*\)', ' ', tex(ans))) or full       # a parenthetical aside does not count
    if not na:
        return False
    for x in dict.fromkeys([na, full]):
        if x in keys or x.replace('-', ' ') in [k.replace('-', ' ') for k in keys]:
            return True
    if lists_match(na, keys):
        return True
    for x in dict.fromkeys([na, full]):
        listing = (re.search(r'\bor\b|;|(?<!\d)/|/(?!\d)', x) or (' and ' in x and not any(' and ' in k for k in keys))
                   or (',' in digits(x) and as_number(x) is None and not any(',' in k for k in keys)))
        ks = keys if x == na else [k for k in keys if as_number(k) is None]   # a number inside an aside does not count
        if not listing and len(x.split()) <= 8 and any(_contains(k, x) for k in ks):
            return True
    tol = q.get('tolerance')
    stripped = re.sub(r'\([^()]*\)', ' ', tex(ans))
    if any(numbers_match(x, q.get('answer') or '', tol) for x in dict.fromkeys([stripped, ans])):
        return True
    kv = as_number(q.get('answer') or '')
    for al in q.get('aliases') or []:
        av = as_number(al)
        if av is None or (kv is not None and abs(av - kv) > 0.5 * abs(kv)):
            continue                           # only near-variants of the key (2,667 for 2,700), not other units
        if numbers_match(ans, al, tol, unscaled=False):
            return True
    return False
