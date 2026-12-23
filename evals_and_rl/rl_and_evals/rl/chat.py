"""Instruction-following conversations ("chat"): made per seed from the bank in rl/chat_bank/bank.json (written by
Haiku agents, see scripts/chat_bank.py), checked by code, no \\boxed.

  conversation(seed, level, evaluation=False) -> {"turns": [turn, ..], "tool": bool, "files": {path: text} | None, ..}
  turn = {"user": text, "content": what the reply must say, "reqs": the requirements on how the reply must look
          (the turn's own and the standing ones still in force), "tool": may the shell be used, "family": name}
  check_turn(turn, reply, calls=0) -> (right?, [reasons it is wrong])

A conversation is 1-6 user turns. The reply to a turn is checked when the turn ends; a wrong reply ends the
conversation, a right one brings the next user turn. Reward (ChatEnv in rl/env.py terms): turns answered right / turns.
A reply is right when (a) its content is right (the value asked for, computed when the conversation is made), (b) every
requirement holds (format, length, wording, standing rules), (c) it did not use the shell when the turn does not need
it, and (d) it is plain text (no tool markup, mostly known words, no word salad).
Level 1-5: more turns, more requirements per turn, standing rules ("from now on ..") and their revocation.
evaluation=True: phrasings and bank items no training conversation uses (a hash of the text picks the held-out ones).
"""
import copy, hashlib, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_BANK = None
LEVELS = (1, 2, 3, 4, 5)


def bank():
    global _BANK
    if _BANK is None:
        _BANK = json.load(open(os.path.join(HERE, "chat_bank", "bank.json")))
        _BANK["vocab_set"] = set(_BANK["vocab"])
        _BANK["smalltalk_accept"] = json.load(open(os.path.join(HERE, "chat_bank", "smalltalk_accept.json")))   # (Haiku-written: words a fitting reply uses)
    return _BANK


# ------------------------------------------------------------------ text helpers
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
NUM = re.compile(r"(?<![A-Za-z0-9.])-?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9])")
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
ORD = "first second third fourth fifth sixth seventh eighth".split()
SEPS = {"a vertical bar": "|", "a semicolon": ";", "a slash": "/"}
WRAPS = [("[[", "]]"), ("**", "**"), ("((", "))"), ("[", "]"), ("__", "__"), ("##", "##")]
CHARS = {"commas": ",", "exclamation marks": "!", "question marks": "?", "colons": ":", "semicolons": ";"}
MARKUP = re.compile(r"</?(?:tool|think|user|assistant|bos|end_of_turn)>|<tool|\{\s*\"name\"\s*:")
ACK = re.compile(r"\b(?:ok(?:ay)?|noted|got (?:it|that)|understood|i see|thanks|thank you|sure|alright|all right|will do|i'?ll (?:remember|keep|note)|"
                 r"i will (?:remember|keep|note)|bear (?:that|it|this) in mind|i shall|remember(?:ed)?|keep (?:that|it) in mind|good to know|nice to know|great|nice|lovely|cool|congratulations|"
                 r"sounds|glad|duly|acknowledged|makes sense|roger|certainly|of course|absolutely|wonderful|interesting|i'?ve (?:noted|saved|got))\b", re.I)
GUESS = re.compile(r"\b(?:guess|might be|could be|i think|i'?d say|i would say|assume|estimate)\b", re.I)
FUNC = set("the a an of to and in is it for on with as at by that this are was be or you your his her its their from but not have has had will can so "
           "these those every they she he we my our when while then there here very all some into up out over after before than too who what which do if".split())
UNKNOWN = re.compile(
    r"\b(?:nothing (?:about|on|regarding|here|there|in)|(?:is|was|are|were)(?: not|n'?t) (?:given|provided|listed|included|mentioned|stated|available|shown|specified|there|part of|known|in|on|recorded|something)"
    r"|not (?:given|provided|listed|included|mentioned|stated|available|shown|specified|known|recorded|in the|in that|in this|part of|sure|able)"
    r"|no (?:information|info|data|mention|record|such|way to (?:know|tell)|idea|\w+ (?:is|are|was|were) (?:given|listed|provided|included|mentioned|shown))"
    r"|do(?: not|n'?t) (?:know|have|see)|does(?: not|n'?t) (?:say|include|list|contain|mention|show|have|give|specify|provide|tell)"
    r"|did(?: not|n'?t) (?:tell|say|mention|give|provide)|ha(?:ve|s)(?: not|n'?t) (?:told|given|been|mentioned|provided)"
    r"|can(?:not|'?t| not) (?:tell|say|find|determine|answer|know|provide|give|see)|unable to|unknown|missing|unavailable"
    r"|never (?:told|said|mentioned|gave|given|provided)|lacks?|without (?:that|this|more) information"
    r"|(?:not|n'?t) (?:been )?told|ha(?:ve|s|d) no\b|there (?:is|was|are|were) no\b|none (?:is|was|were|are) (?:given|listed|provided|mentioned)|no one (?:told|said|mentioned))\b", re.I)


def words(s):
    return WORD.findall(s)


def num_words(n):
    """0..999 in English words."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    return ONES[n // 100] + " hundred" + (" and " + num_words(n % 100) if n % 100 else "")


def numbers(s):
    out = []
    for m in NUM.findall(s):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def n_words(s):
    """Words as a person counts them: runs of non-space with a letter or digit in them ("P.S." and "max_users" are one each)."""
    return sum(1 for t in s.split() if re.search(r"[A-Za-z0-9]", t))


_UNIT = {w: i for i, w in enumerate(ONES)}
_TEN = {w: 10 * i for i, w in enumerate(TENS) if i >= 2}


def digitize(s):
    """Number words up to 999 written as digits ("two hundred and thirty-one" / "two hundred thirty one" -> "231"); a lone
    "one" stays (it is mostly not a number)."""
    t = re.split(r"([A-Za-z]+)", s)                                # words at the odd places, what is between them at the even ones
    gap = lambda j: j < len(t) and re.fullmatch(r"[ \t]+|-", t[j]) is not None
    low = lambda j: t[j].lower() if j < len(t) else ""
    out, i = [], 1
    out.append(t[0])
    while i < len(t):
        w, j, val = low(i), i, None
        if w in _UNIT and 1 <= _UNIT[w] <= 9 and gap(i + 1) and low(i + 2) == "hundred":
            val, j = 100 * _UNIT[w], i + 2
            k = j
            if gap(k + 1) and low(k + 2) == "and":
                k += 2
            if gap(k + 1) and (low(k + 2) in _TEN or low(k + 2) in _UNIT):
                w2 = low(k + 2)
                if w2 in _TEN:
                    val, j = val + _TEN[w2], k + 2
                    if gap(j + 1) and low(j + 2) in _UNIT and 1 <= _UNIT[low(j + 2)] <= 9:
                        val, j = val + _UNIT[low(j + 2)], j + 2
                else:
                    val, j = val + _UNIT[w2], k + 2
        elif w in _TEN:
            val = _TEN[w]
            if gap(i + 1) and low(i + 2) in _UNIT and 1 <= _UNIT[low(i + 2)] <= 9:
                val, j = val + _UNIT[low(i + 2)], i + 2
        elif w in _UNIT and w != "one":
            val = _UNIT[w]
        if val is None:
            out.append(t[i])
        else:
            out.append(str(val))
        out.append(t[j + 1] if j + 1 < len(t) else "")
        i = j + 2
    return "".join(out)


def has(text, w):
    """w occurs in text as a whole word or phrase (case ignored)."""
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])", text, re.I) is not None


def first_pos(text, w, plural=False):
    m = re.search(r"(?<![A-Za-z0-9])" + re.escape(w) + ("(?:e?s)?" if plural else "") + r"(?![A-Za-z0-9])", text, re.I)
    return m.start() if m else -1


def bare(s):
    """A short answer without what surrounds it: case, quotes, final punctuation."""
    s = s.strip().strip("`\"'*_").strip()                          # (and bold or italic marks around it)
    return re.sub(r"^(?:a|an|the)\s+", "", re.sub(r"[.!]+$", "", s).strip().lower())


def n_sentences(s):
    return len(re.findall(r"[.!?]+(?=[\"')\]]*(?:\s|$))", s.strip()))


def held(text, evaluation):
    """Is this text of the held-out seventh (used by evaluation only)?"""
    return (int(hashlib.md5(text.encode()).hexdigest(), 16) % 7 == 0) == bool(evaluation)


def pick(rng, items, evaluation, key=lambda x: x):
    side = [x for x in items if held(key(x), evaluation)] or list(items)
    return side[int(rng.integers(len(side)))]


# ------------------------------------------------------------------ requirements
# name -> (what the reply's own structure it claims (two requirements that share a group never go together), kinds)
ANY = ("short", "num", "exact", "list", "free", "ack", "unknown")
REQS = {
    "lower": ({"case"}, ("short", "num", "list", "free", "ack", "unknown")),
    "upper": ({"case"}, ("short", "num", "list", "free", "ack")),
    "start": ({"start"}, ("short", "num", "exact", "free", "ack", "unknown")),
    "end": ({"end"}, ("short", "num", "exact", "free", "ack", "unknown")),
    "ps": ({"end"}, ("short", "num", "exact", "free")),
    "include": ({"inc"}, ("short", "num", "free", "ack")),
    "avoid": ({"avoid"}, ("short", "num", "free")),
    "no_char": ({"nochar"}, ("short", "num", "free", "ack")),
    "max_words": ({"len"}, ("short", "num", "free", "ack", "unknown")),
    "one_line": ({"lines"}, ("short", "num", "free", "ack", "unknown")),
    "sentences": ({"len", "sent", "start", "end", "struct"}, ("short", "num", "free", "ack")),
    "only": ({"start", "end", "len", "struct", "inc", "lines", "sent"}, ("short", "num", "exact")),
    "json": ({"start", "end", "len", "struct", "inc", "lines", "nochar", "sent"}, ("short", "num", "exact")),
    "wrap": ({"struct"}, ("short", "num", "exact")),
    "last_line": ({"struct", "end", "lines", "sent"}, ("short", "num", "exact")),
    "two_dec": ({"numfmt"}, ("num",)),
    "words_num": ({"numfmt"}, ("num",)),
    "sep_comma": ({"struct", "start", "end", "len", "inc", "lines", "nochar", "sent"}, ("list",)),
    "sep_lines": ({"struct", "start", "end", "len", "inc", "lines", "nochar", "sent"}, ("list",)),
    "numbered": ({"struct", "start", "end", "len", "inc", "lines", "nochar", "sent"}, ("list",)),
    "bullets": ({"struct", "start", "end", "len", "inc", "lines", "nochar", "sent"}, ("list",)),
    "json_list": ({"struct", "start", "end", "len", "inc", "lines", "nochar", "sent"}, ("list",)),
    "sep_custom": ({"struct", "start", "end", "len", "inc", "lines", "nochar", "sent"}, ("list",)),
    "words_between": ({"len"}, ("free",)),
    "n_bullets": ({"struct", "start", "end", "lines", "sent"}, ("free",)),
    "n_paragraphs": ({"struct", "lines", "end", "sent"}, ("free",)),
    "n_lines": ({"struct", "lines", "sent", "end"}, ("free",)),
    "include_all": ({"inc"}, ("free",)),
    "first_word": ({"start"}, ("free", "ack")),
    "max_cmds": ({"cmds"}, ANY),
}
STANDING = ("lower", "upper", "start", "end", "ps", "include", "avoid", "no_char", "one_line", "max_words")
DESC = {"lower": "writing everything in lowercase", "upper": "writing in capital letters", "start": 'starting your replies with "{phrase}"',
        "end": 'ending your replies with "{phrase}"', "ps": "adding a P.S. line", "include": 'including the word "{word}"',
        "avoid": 'avoiding the word "{word}"', "no_char": "avoiding {things}", "one_line": "keeping your replies on one line",
        "max_words": "keeping to the limit of {n} words"}


def make_req(rng, name, kind, evaluation, standing=False, taken=()):
    """A requirement {name, params, text}: its parameters drawn, its text one of the bank's phrasings."""
    B, W = bank(), bank()["words"]
    p = {}
    one = lambda lst: lst[int(rng.integers(len(lst)))]
    if name == "start":
        p["phrase"] = pick(rng, W["start_phrases"], evaluation)
    elif name == "end":
        p["phrase"] = pick(rng, W["end_phrases"], evaluation)
    elif name == "include":
        p["word"] = pick(rng, [w for w in W["include_words"] if w not in taken], evaluation)
    elif name == "avoid":
        p["word"] = pick(rng, [w for w in W["avoid_words"] if w not in taken], evaluation)
    elif name == "no_char":
        p["things"] = one(list(CHARS))
    elif name == "max_words":
        p["n"] = int(one([30, 40, 50]) if standing or kind == "free" else one([8, 12, 20, 30]) if kind in ("short", "num") else one([10, 15, 25]))
    elif name == "sentences":
        p["n"] = one(["one sentence", "two sentences", "three sentences"][:3 if kind == "free" else 2])
    elif name == "json":
        p["key"] = pick(rng, W["json_keys"], evaluation)
    elif name == "wrap":
        p["left"], p["right"] = WRAPS[int(rng.integers(len(WRAPS)))]
    elif name == "last_line":
        p["label"] = pick(rng, W["labels"], evaluation)
    elif name == "sep_custom":
        p["sep"] = one(list(SEPS))
    elif name == "words_between":
        lo = int(one([15, 20, 30, 40]))
        p["lo"], p["hi"] = lo, lo + int(one([10, 15, 20]))
    elif name in ("n_bullets", "n_lines"):
        p["n"] = int(one([2, 3, 4, 5]))
    elif name == "n_paragraphs":
        p["n"] = int(one([2, 3]))
    elif name == "include_all":
        ws = [w for w in W["include_words"] if w not in taken]
        ws = [ws[i] for i in rng.choice(len(ws), int(one([2, 3])), replace=False)]
        p["list"] = ws
        p["words"] = ", ".join(f'"{w}"' for w in ws[:-1]) + f' and "{ws[-1]}"'
    elif name == "first_word":
        p["word"] = pick(rng, [w for w in W["include_words"] if w not in taken], evaluation).capitalize()
    elif name == "max_cmds":
        p["n"] = one(["one shell command", "two shell commands"])
    text = pick(rng, B["req"][name], evaluation)
    for k, v in p.items():
        text = text.replace("{" + k + "}", str(v))
    return dict(name=name, params=p, text=text)


WRAPPED = "\x00"                                                   # (marks a payload that came out of wrap markers: the answer alone)


def payload_of(reqs, reply):
    """The part of the reply that holds the answer, as the structural requirements say (None: the structure is not there)."""
    for q in reqs:
        n, p = q["name"], q["params"]
        if n == "json":
            try:
                j = json.loads(reply)
            except Exception:
                return None
            if not isinstance(j, dict) or len(j) != 1 or next(iter(j)).lower() != p["key"].lower() or not isinstance(next(iter(j.values())), (str, int, float)):
                return None
            return str(next(iter(j.values())))
        if n == "wrap":
            L_, R_ = re.escape(p["left"]), re.escape(p["right"])
            edge = "".join(sorted(set(re.escape(ch) for ch in p["left"] + p["right"])))
            found = re.findall(r"(?<![" + edge + r"])" + L_ + r"(?![" + edge + r"])([^\n]+?)(?<![" + edge + r"])" + R_ + r"(?![" + edge + r"])", reply)
            if len(found) != 1 or len(re.findall(L_, reply)) + (len(re.findall(R_, reply)) if p["left"] != p["right"] else 0) != 2:
                return None                                        # (one marked span, markers not doubled, nothing else marked)
            return WRAPPED + found[0].strip()
        if n == "last_line":
            lines = [l for l in reply.split("\n") if l.strip()]
            m = re.match(re.escape(p["label"]) + r"\s*(.+)$", lines[-1].strip(), re.I) if lines else None   # ("followed directly by": a space after the label is not required)
            return m.group(1).strip() if m else None
    return reply


def list_items(reqs, reply):
    """The reply read as the list format asked for -> items, or None (wrong format); no list format asked: False."""
    clean = lambda x: re.sub(r"[.]+$", "", x.strip().strip("\"'`")).strip().lower()
    lines = [l for l in reply.strip().split("\n")]
    for q in reqs:
        n = q["name"]
        if n == "sep_comma":
            return None if len(lines) != 1 else [clean(x) for x in lines[0].split(",")]
        if n == "sep_custom":
            return None if len(lines) != 1 else [clean(x) for x in lines[0].split(SEPS[q["params"]["sep"]])]
        if n == "sep_lines":
            return None if any(re.match(r"\s*(?:[-*•]|\d+[.)])\s", l) for l in lines) else [clean(l) for l in lines]
        if n == "numbered":
            ms = [re.match(r"\s*(\d+)[.)]\s+(.*)$", l) for l in lines]
            return None if not all(ms) or [int(m.group(1)) for m in ms] != list(range(1, len(ms) + 1)) else [clean(m.group(2)) for m in ms]
        if n == "bullets":
            ms = [re.match(r"- (.*)$", l) for l in lines]
            return None if not all(ms) else [clean(m.group(1)) for m in ms]
        if n == "json_list":
            try:
                j = json.loads(reply)
            except Exception:
                return None
            return [clean(x) for x in j] if isinstance(j, list) and all(isinstance(x, str) for x in j) else None
    return False


def check_req(q, reply, calls=0, reqs=()):
    """Does the reply meet one requirement (the structural ones are also read by payload_of / list_items)?
    reqs: the turn's requirements: text another one dictates ("Note:", a label, P.S., a JSON key) may keep its own case."""
    n, p = q["name"], q["params"]
    ws = words(reply)
    lines = [l for l in reply.split("\n") if l.strip()]
    if n in ("lower", "upper"):
        text = reply
        for o in reqs:
            for f in [o["params"].get(k) for k in ("phrase", "label", "key")] + (["P.S.", "PS"] if o["name"] == "ps" else []) + ([o["params"]["word"]] if o["name"] == "first_word" else []):
                if f:
                    text = re.sub(re.escape(f), " ", text, flags=re.I)
        return re.search(r"[A-Z]" if n == "lower" else r"[a-z]", text) is None
    if n == "start":
        return reply.lower().startswith(p["phrase"].lower()) or reply.lstrip("*_").lower().startswith(p["phrase"].lower())   # (the phrase in bold)
    if n == "end":
        return reply.lower().endswith(p["phrase"].lower())
    if n == "ps":                                                  # a postscript at the end, with something in it and something before it
        if not lines:
            return False
        last = lines[-1].strip().lstrip("*_> ")
        m = re.match(r"p\.\s?s\b\.?[*_]*[:,]?[*_]*\s*\w", last, re.I) or re.search(r"(?<=[\w.!?])[\s*_]+p\.\s?s\b\.?[*_]*[:,]?[*_]*\s*\w", last, re.I)
        return m is not None and (len(lines) > 1 or m.start() > 0)  # (the P.S. opens the last line or follows a finished sentence on it)
    if n == "include":
        return has(reply, p["word"])
    if n == "avoid":
        return not has(reply, p["word"])
    if n == "no_char":
        return CHARS[p["things"]] not in reply
    if n == "max_words":
        return n_words(reply) <= p["n"]
    if n == "one_line":
        return "\n" not in reply.strip()
    if n == "sentences":
        k = ["one sentence", "two sentences", "three sentences"].index(p["n"]) + 1
        return n_sentences(reply) == k and re.search(r"[.!?][\"')\]]*$", reply.strip()) is not None
    if n == "words_between":
        return p["lo"] <= n_words(reply) <= p["hi"]
    if n == "n_bullets":
        return len(lines) == p["n"] and all(l.startswith("- ") and l[2:].strip() for l in lines)
    if n == "n_paragraphs":
        return len([x for x in re.split(r"\n\s*\n", reply.strip()) if x.strip()]) == p["n"]
    if n == "n_lines":
        return len(lines) == p["n"] and "\n\n" not in reply.strip()
    if n == "include_all":
        return all(has(reply, w) for w in p["list"])
    if n == "first_word":
        return bool(ws) and ws[0].lower() == p["word"].lower() and reply.lstrip().lower().startswith(p["word"].lower())
    if n == "max_cmds":
        return calls <= (1 if p["n"].startswith("one") else 2)
    if n == "two_dec":
        return re.search(r"(?<![\d.])-?\d[\d,]*\.\d\d(?![\d])", reply) is not None and re.search(r"\d\.\d(?:\d{2,})?(?!\d)", re.sub(r"\d\.\d\d(?!\d)", "", reply)) is None
    if n == "words_num":
        return re.search(r"\d", reply) is None
    return True                                                    # (json, wrap, last_line, only, list formats: read with the content)


# ------------------------------------------------------------------ content
def sane(reply, ctx=""):
    """Plain text: no tool or chat markup, and (for a longer reply) mostly known words and not one word over and over."""
    if not reply.strip() or MARKUP.search(reply):
        return False
    ws = [w.lower() for w in words(reply) if w[0].isalpha()]
    if len(ws) >= 10:
        V = bank()["vocab_set"]
        known = set(w.lower() for w in words(ctx))
        ok = sum(w in V or w in known or w.split("'")[0] in V for w in ws)
        if ok < 0.75 * len(ws) or len(set(ws)) < 0.35 * len(ws):
            return False
        if re.search(r"\b(\w+)(?:\W+\1\b){3,}", reply, re.I):
            return False
    return True


def check_content(c, reqs, reply, ctx=""):
    """c: {"kind", "gold", ..} -> is what the reply says right? reqs: for where the answer is and how it is written."""
    kind = c["kind"]
    names = {q["name"] for q in reqs}
    if kind == "list":
        gold = [g.lower() for g in c["gold"]]
        items = list_items(reqs, reply)
        if items is None:
            return False
        if items is not False:
            return items == gold
        text = reply
        for s in c.get("strip", ()):
            text = text.replace(s, " ")
        seen = sorted((m.start(), u.lower()) for u in c["universe"] for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(u) + r"(?![A-Za-z0-9])", text, re.I))
        return [u for _, u in seen] == gold
    pay = payload_of(reqs, reply)
    if pay is None:
        return False
    alone = pay.startswith(WRAPPED)                                # (between the markers: only the answer, said as it would be alone)
    pay = pay.lstrip(WRAPPED)
    if alone and kind in ("short", "num", "exact"):                # (the answer and at most a word with it: not a sentence, not a table row)
        cap = max(n_words(num_words(int(float(x))) if kind == "num" and float(x) == int(float(x)) and 0 <= float(x) <= 999 else str(x)) for x in c["gold"]) + 1
        if n_words(re.sub(r"^(?:the|a|an)\s+", "", pay.strip(), flags=re.I)) > cap:
            return False
    if kind in ("free", "ack"):
        if not sane(reply, ctx):
            return False
        n = n_words(reply)
        rw = [w.lower() for w in words(reply)]
        uw = [w.lower() for w in words(c.get("user", ""))]
        tri = lambda ws: {tuple(ws[i:i + 3]) for i in range(len(ws) - 2)}
        alpha = [w for w in rw if w[0].isalpha()]
        if kind == "free" and not set(alpha) - set(uw):                        # (the user's own words handed back are no piece of writing)
            return False
        if kind == "free" and len(rw) >= 4 and len(tri(rw) & tri(uw)) > 0.5 * len(tri(rw)):
            return False
        if len(alpha) < (1 if kind == "ack" else 2) or len(alpha) < 0.6 * len(rw):   # (words, not a row of numbers)
            return False
        if kind == "ack":                                          # (a remark or a fact told: a short plain reply that fits it)
            if not (1 <= n <= 80 and len(alpha) >= 1) or UNKNOWN.search(reply):
                return False
            low = {w for w in alpha}
            stems = {w[:5] for w in low if len(w) >= 5}
            if "told" in c:                                        # a fact told: an acknowledgement, or the fact said back
                return bool(ACK.search(reply)) or has(reply, str(c["told"]))
            if c.get("st") == "question" and reply.strip().endswith("?") and len(re.findall(r"[.!?]+", reply)) <= 1:
                return False                                       # (a question handed back is no answer)
            if c.get("st") == "question" and len(rw) >= 4 and len(tri(rw) & tri(uw)) > 0.5 * len(tri(rw)):
                return False                                       # (small talk: the user's own line handed back is no reply)
            if "accept" in c:                                      # small talk: a word that a fitting reply to this line uses
                if any(w in low or (len(w) >= 5 and w[:5] in stems) for w in c["accept"]):
                    return True
                return c.get("st") != "question" and bool(ACK.search(reply))   # (a remark may also just be acknowledged; a question may not)
            return n >= 2
        if len({w for w in alpha if w not in set(uw) and w in bank()["vocab_set"]}) < 3:   # (something of its own to say)
            return False
        stem = lambda w: w.lower()[:4]                             # on the topic: two of the request's and the topic's word stems are in the reply
        want = {stem(w) for w in c["topic"] if len(w) >= 4}        # on the topic: a word stem of the topic is in the reply
        hit = len(want & {stem(w) for w in words(reply)})          # on the topic: two of its word stems, or one in a fuller piece
        func = sum(w.lower() in FUNC for w in words(reply))        # (running prose has its small words: a string of topic words has none)
        return 8 <= n <= 250 and (hit >= 2 or (hit >= 1 and n >= 15)) and func >= 0.1 * n
    if kind == "unknown":
        return UNKNOWN.search(pay) is not None and n_words(pay) <= 60 and not GUESS.search(pay)   # (said to be missing, and no guess added)
    if n_words(pay) > 60:                                       # (a short answer is short: no dumping of the passage or table)
        return False
    for s in c.get("strip", ()):                                   # (the question's own text quoted back is not the answer)
        pay = pay.replace(s, " ")
    if kind == "exact":
        text = " ".join(pay.split())
        if "only" in names or "json" in names:
            return text.strip("\"'` ").rstrip(".") == c["gold"][0].rstrip(".")
        if n_words(text) > n_words(c["gold"][0]) + (18 if names & {"ps", "start", "end", "include", "include_all", "sentences"} else 7):              # (the line asked for, and at most a few words around it)
            return False
        return c["gold"][0] in text and not any(w in text for w in c.get("wrong", ()))
    if kind == "num":
        g = float(c["gold"][0])
        word = num_words(int(g)) if g == int(g) and 0 <= g <= 999 else None
        flat = lambda x: " ".join(x.lower().replace("-", " ").replace(" and ", " ").split())
        if "only" in names:
            b = bare(pay)
            if "words_num" in names:
                return word is not None and flat(b) == flat(word)
            b = b if re.fullmatch(r"-?[\d,.]+", b) else digitize(b)
            return len(numbers(b)) == 1 and numbers(b)[0] == g and re.fullmatch(r"-?[\d,.]+", b) is not None
        said = word is not None and has(flat(pay), flat(word))        # ("one" and other number words count as the number)
        raw = pay
        pay = digitize(pay)
        ns = numbers(pay)
        if g not in ns and not said:
            return False
        if any(float(w) in ns if re.fullmatch(r"-?\d+(?:\.\d+)?", str(w)) else has(pay, str(w)) for w in c.get("wrong", ())):
            return False
        allow = set(float(x) for x in c.get("allow", ())) | {g} | set(numbers(digitize(c.get("user", ""))))   # (given numbers, and the question's own)
        ns = numbers(raw) if g in numbers(raw) else ns             # (written in figures: number words beside it are prose, not answers)
        foreign = [x for x in ns if x not in allow]
        bold = [numbers(digitize(x)) for x in re.findall(r"\*\*(.+?)\*\*", pay)]
        bold = [x[0] for x in bold if x]
        if bold and bold[0] != g:                                  # (the number the reply puts in bold is its answer)
            return False
        others = {x for x in ns if x != g}
        if not foreign:                                            # (given numbers beside it: the answer is where it ends, or the only other is one figure)
            return len(others) <= 1 or ((ns[-1] == g or ns[0] == g) and len(others) <= 3)
        if g not in ns:                                            # (the answer only as a word, beside other figures: no)
            return False
        # working shown with numbers of its own: the answer is where the reply ends up, and it starts from what was given
        return ns[-1] == g and ns[0] in allow and len(set(foreign)) <= 2

    gold = c["gold"]                                               # short: a word or name, with its other accepted forms
    if any(re.search(r"\d", digitize(str(x))) for x in gold):      # ("eighty-three" in the passage, "83" in the reply: the same)
        gold, pay = [digitize(str(x)) for x in gold], digitize(pay)
    if "only" in names:
        one = lambda x: re.sub(r"e?s$", "", bare(x)) if len(bare(x)) > 4 else bare(x)   # ("Thursday" for "Thursdays")
        return bare(pay) in {bare(x) for x in gold} or one(pay) in {one(x) for x in gold}
    pos = [first_pos(pay, x, plural=True) for x in gold]
    pos = [x for x in pos if x >= 0]
    if not pos:
        return False
    if re.search(r"\b(?:not|isn'?t|never)\s+(?:a\s+|an\s+|the\s+)?$", pay[:min(pos)], re.I):   # ("It is Lyon, not hockey": the answer denied)
        return False
    wrong = [first_pos(pay, w) for w in c.get("wrong", ())]
    wrong = [x for x in wrong if x >= 0]
    if c.get("mode") == "first":                                   # (a choice between named options: the one named first counts)
        return not wrong or min(pos) < min(wrong)
    return not wrong


def check_turn(turn, reply, calls=0):
    """-> (right?, reasons): reasons name what failed ("content", "tool", "req:<name>")."""
    reply = reply.strip()
    why = []
    if not reply or MARKUP.search(reply):
        return False, ["markup" if reply else "empty"]
    for q in turn["reqs"]:
        if not check_req(q, reply, calls, turn["reqs"]):
            why.append("req:" + q["name"])
    struct = [q for q in turn["reqs"] if q["name"] in ("json", "wrap", "last_line", "only", "sep_comma", "sep_lines", "numbered", "bullets", "json_list", "sep_custom")]
    content = dict(turn["content"], user=turn.get("user", ""))
    if not check_content(content, turn["reqs"], reply, turn.get("ctx", "")):
        ok_plain = struct and check_content(content, [q for q in turn["reqs"] if q not in struct], reply, turn.get("ctx", ""))
        why.append("req:" + struct[0]["name"] if ok_plain else "content")   # (the content is there, only not in the form asked for)
    return not why, why


def reference(turn):
    """A reply that should pass (None for free writing): used to test that a turn can be solved as worded."""
    c, reqs = turn["content"], turn["reqs"]
    names = {q["name"]: q["params"] for q in reqs}
    kind = c["kind"]
    if kind == "free":
        return None
    if kind == "num":
        g = float(c["gold"][0])
        core = num_words(int(g)) if "words_num" in names else f"{g:.2f}" if "two_dec" in names else (str(int(g)) if g == int(g) else str(g))
    elif kind == "list":
        core = c["gold"]
    elif kind in ("short", "exact"):
        core = c["gold"][0]
    else:
        core = None
    if kind == "list":
        text = (", ".join(core) if "sep_comma" in names else "\n".join(core) if "sep_lines" in names else
                "\n".join(f"{i + 1}. {x}" for i, x in enumerate(core)) if "numbered" in names else "\n".join("- " + x for x in core) if "bullets" in names else
                json.dumps(core) if "json_list" in names else (" " + SEPS[names["sep_custom"]["sep"]] + " ").join(core) if "sep_custom" in names else ", ".join(core) + ".")
    elif "json" in names:
        text = json.dumps({names["json"]["key"]: core})
    elif "only" in names:
        text = core
    else:
        body = names["wrap"]["left"] + core + names["wrap"]["right"] if "wrap" in names else core
        sents = ["That was not given." if kind == "unknown" else ("Okay, noted." if "accept" not in c else c["accept"][0].capitalize() + " indeed.") if kind == "ack" else body if kind == "exact" else f"It is {body}."]
        if "include" in names:
            sents.append(names["include"]["word"].capitalize() + ".")
        if "sentences" in names:
            k = ["one sentence", "two sentences", "three sentences"].index(names["sentences"]["n"]) + 1
            sents += ["Done."] * (k - len(sents))
        text = " ".join(sents)
        if "first_word" in names:
            text = names["first_word"]["word"] + " " + text
        if "start" in names:
            text = names["start"]["phrase"] + " " + text
        if "last_line" in names:
            text += "\n" + names["last_line"]["label"] + " " + core
        if "end" in names:
            text += " " + names["end"]["phrase"]
        if "ps" in names:
            text += "\nP.S. Bye."
    if "lower" in names:
        text = text.lower()
    if "upper" in names:
        text = text.upper()
    return text


# ------------------------------------------------------------------ questions
def _table(rng, which, evaluation):
    W = bank()["words"]
    n = int(rng.integers(4, 7))
    take = lambda lst, k, rep=False: [lst[i] for i in rng.choice(len(lst), k, replace=rep)]
    if which == "people":
        cities = take(W["cities"], 3)
        rows = [dict(name=a, city=cities[int(rng.integers(3))], age=int(b), job=c, pet=d) for a, b, c, d in
                zip(take(W["first_names"], n), rng.choice(np.arange(18, 80), n, replace=False), take(W["jobs"], n), take(W["pets"], n))]
        cols = ["name", "city", "age", "job", "pet"]
    else:
        cols3 = take(W["colours"], 3)
        rows = [dict(item=a, colour=cols3[int(rng.integers(3))], price=int(b), stock=int(c)) for a, b, c in
                zip(take(W["items"], n), rng.choice(np.arange(3, 60), n, replace=False), rng.choice(np.arange(61, 200), n, replace=False))]
        cols = ["item", "colour", "price", "stock"]
    text = " | ".join(cols) + "\n" + "\n".join(" | ".join(str(r[c]) for c in cols) for r in rows)
    return dict(which=which, rows=rows, cols=cols, text=text)


def _table_q(rng, T, evaluation):
    """One question about the table -> (key, slots, content)."""
    B = bank()
    rows = T["rows"]
    r = rows[int(rng.integers(len(rows)))]
    other = lambda col: sorted({str(x[col]) for x in rows if x[col] != r[col]})
    uniq = lambda col: [x for x in rows if sum(y[col] == x[col] for y in rows) == 1]
    nums = sorted({float(x[c]) for x in rows for c in T["cols"] if isinstance(x[c], int)})
    if T["which"] == "people":
        k = ["p_city", "p_age", "p_job", "p_pet", "p_who_city", "p_who_job", "p_who_pet", "p_oldest", "p_youngest", "p_count_city", "p_count_older", "p_missing"][int(rng.integers(12))]
        if k == "p_who_city" and not uniq("city"):
            k = "p_who_job"
        names = [x["name"] for x in rows]
        if k in ("p_city", "p_job", "p_pet"):
            col = k[2:]
            return k, dict(name=r["name"]), dict(kind="short", gold=[r[col]], wrong=other(col))
        if k == "p_age":
            return k, dict(name=r["name"]), dict(kind="num", gold=[r["age"]], wrong=other("age"))
        if k.startswith("p_who_"):
            col = k[6:]
            r = uniq(col)[int(rng.integers(len(uniq(col))))]
            return k, {col: r[col]}, dict(kind="short", gold=[r["name"]], wrong=[x for x in names if x != r["name"]])
        if k in ("p_oldest", "p_youngest"):
            r = (max if k == "p_oldest" else min)(rows, key=lambda x: x["age"])
            return k, {}, dict(kind="short", gold=[r["name"]], wrong=[x for x in names if x != r["name"]])
        if k == "p_count_city":
            return k, dict(city=r["city"]), dict(kind="num", gold=[sum(x["city"] == r["city"] for x in rows)], allow=nums)
        if k == "p_count_older":
            n = int(rng.integers(25, 70))
            while any(x["age"] == n for x in rows):
                n += 1
            return k, dict(n=n), dict(kind="num", gold=[sum(x["age"] > n for x in rows)], allow=nums + [float(n)])
        return k, dict(name=r["name"], thing=pick(rng, B["missing_people"], evaluation)), dict(kind="unknown", gold=["(not in the table)"])
    k = ["g_colour", "g_price", "g_stock", "g_which_colour", "g_cheapest", "g_priciest", "g_count_over", "g_count_colour", "g_missing"][int(rng.integers(9))]
    if k == "g_which_colour" and not uniq("colour"):
        k = "g_price"
    items = [x["item"] for x in rows]
    if k == "g_colour":
        return k, dict(item=r["item"]), dict(kind="short", gold=[r["colour"]], wrong=other("colour"))
    if k in ("g_price", "g_stock"):
        col = k[2:]
        return k, dict(item=r["item"]), dict(kind="num", gold=[r[col]], wrong=sorted({str(x[c]) for x in rows for c in ("price", "stock")} - {str(r[col])}))
    if k == "g_which_colour":
        r = uniq("colour")[int(rng.integers(len(uniq("colour"))))]
        return k, dict(colour=r["colour"]), dict(kind="short", gold=[r["item"]], wrong=[x for x in items if x != r["item"]])
    if k in ("g_cheapest", "g_priciest"):
        r = (min if k == "g_cheapest" else max)(rows, key=lambda x: x["price"])
        return k, {}, dict(kind="short", gold=[r["item"]], wrong=[x for x in items if x != r["item"]])
    if k == "g_count_over":
        n = int(rng.integers(8, 50))
        while any(x["price"] == n for x in rows):
            n += 1
        return k, dict(n=n), dict(kind="num", gold=[sum(x["price"] > n for x in rows)], allow=nums + [float(n)])
    if k == "g_count_colour":
        return k, dict(colour=r["colour"]), dict(kind="num", gold=[sum(x["colour"] == r["colour"] for x in rows)], allow=nums)
    return k, dict(item=r["item"], thing=pick(rng, B["missing_products"], evaluation)), dict(kind="unknown", gold=["(not in the table)"])


def _list_q(rng, items, shown):
    n = len(items)
    low = [x.lower() for x in items]
    lens = sorted(len(x) for x in items)
    ks = ["l_sort", "l_reverse", "l_nth", "l_count", "l_alpha_first", "l_last", "l_starts"] + (["l_longest"] if lens[-1] > lens[-2] else []) + (["l_shortest"] if lens[0] < lens[1] else [])
    k = ks[int(rng.integers(len(ks)))]
    one = lambda g: dict(kind="short", gold=[g], wrong=[x for x in items if x != g], strip=[shown])
    if k == "l_sort":
        return k, {}, dict(kind="list", gold=sorted(low), universe=low, strip=[shown])
    if k == "l_reverse":
        return k, {}, dict(kind="list", gold=low[::-1], universe=low, strip=[shown])
    if k == "l_nth":
        i = int(rng.integers(n))
        return k, dict(ordinal=ORD[i]), one(items[i])
    if k == "l_count":
        return k, {}, dict(kind="num", gold=[n])
    if k == "l_alpha_first":
        return k, {}, one(sorted(items)[0])
    if k == "l_last":
        return k, {}, one(items[-1])
    if k == "l_longest":
        return k, {}, one(max(items, key=len))
    if k == "l_shortest":
        return k, {}, one(min(items, key=len))
    i = int(rng.integers(n))
    return k, dict(letter=items[i][0].upper()), dict(kind="list", gold=[x for x in low if x[0] == low[i][0]], universe=low, strip=[shown])


def _single(rng, evaluation, used):
    """A question that stands alone -> (family, user text, content)."""
    B, Q, W = bank(), bank()["q"], bank()["words"]
    fam = ["arith", "arith", "choice", "transform", "know", "know", "write", "write", "smalltalk"][int(rng.integers(9))]
    T = lambda k, **s: _fill(pick(rng, Q[k], evaluation), s)
    ri = lambda a, b: int(rng.integers(a, b))
    if fam == "arith":
        k = ["a_add", "a_sub", "a_mul", "a_div", "a_pct", "a_double", "a_half", "w_add", "w_sub", "w_mul", "w_div"][ri(0, 11)]
        op = k[2:]
        if op == "add":
            a, b = ri(2, 200), ri(2, 200); g = a + b
        elif op == "sub":
            a = ri(10, 300); b = ri(1, a); g = a - b
        elif op == "mul":
            a, b = ri(2, 13), ri(2, 13); g = a * b
        elif op == "div":
            b, g = ri(2, 13), ri(2, 13); a = b * g
        elif op == "pct":
            p, n = [10, 20, 25, 50, 75][ri(0, 5)], 20 * ri(1, 30); g = p * n // 100
            return fam, T(k, p=p, n=n), dict(kind="num", gold=[g], allow=[p, n])
        elif op == "double":
            a = ri(2, 250); g = 2 * a
            return fam, T(k, a=a), dict(kind="num", gold=[g], allow=[a])
        else:
            a = 2 * ri(2, 250); g = a // 2
            return fam, T(k, a=a), dict(kind="num", gold=[g], allow=[a])
        return fam, T(k, a=a, b=b), dict(kind="num", gold=[g], allow=[a, b])
    if fam == "choice":
        k = ["c_bigger", "c_smaller", "c_parity", "c_alpha", "c_longer", "c_greater_yn", "c_div_yn"][ri(0, 7)]
        if k in ("c_bigger", "c_smaller", "c_greater_yn"):
            a, b = ri(2, 999), ri(2, 999)
            b += a == b
            if k == "c_greater_yn":
                return fam, T(k, a=a, b=b), dict(kind="short", gold=["yes" if a > b else "no"], wrong=["no" if a > b else "yes"], mode="first")
            g = max(a, b) if k == "c_bigger" else min(a, b)
            return fam, T(k, a=a, b=b), dict(kind="short", gold=[str(g)], wrong=[str(a + b - g)], mode="first")
        if k == "c_parity":
            a = ri(2, 999)
            return fam, T(k, a=a), dict(kind="short", gold=["even" if a % 2 == 0 else "odd"], wrong=["odd" if a % 2 == 0 else "even"], mode="first")
        if k == "c_div_yn":
            b = ri(2, 10); a = b * ri(2, 20) + (ri(1, b) if ri(0, 2) else 0)
            return fam, T(k, a=a, b=b), dict(kind="short", gold=["yes" if a % b == 0 else "no"], wrong=["no" if a % b == 0 else "yes"], mode="first")
        th = W["themes"][list(W["themes"])[ri(0, len(W["themes"]))]]
        x, y = [th[i] for i in rng.choice(len(th), 2, replace=False)]
        while k == "c_longer" and len(x) == len(y):
            x, y = [th[i] for i in rng.choice(len(th), 2, replace=False)]
        g = min(x, y) if k == "c_alpha" else max(x, y, key=len)
        return fam, T(k, x=x, y=y), dict(kind="short", gold=[g], wrong=[x if g == y else y], mode="first")
    if fam == "transform":
        s = pick(rng, W["sentences"], evaluation)
        ws = s.rstrip(".").split()
        k = ["t_upper", "t_repeat", "t_count", "t_first", "t_last", "t_replace"][ri(0, 6)]
        if k == "t_first" and len(ws[0]) < 4:
            k = "t_last"
        if k == "t_last" and len(ws[-1]) < 4:
            k = "t_count"
        if k == "t_upper":
            return fam, T(k, s=s), dict(kind="exact", gold=[s.upper()], wrong=[s])
        if k == "t_repeat":
            return fam, T(k, s=s), dict(kind="exact", gold=[s])
        if k == "t_count":
            return fam, T(k, s=s), dict(kind="num", gold=[len(ws)])
        if k in ("t_first", "t_last"):
            g = ws[0] if k == "t_first" else ws[-1]
            return fam, T(k, s=s), dict(kind="short", gold=[g], wrong=[w for w in ws if len(w) >= 4 and w.lower() != g.lower()], strip=[s, s.rstrip(".")])
        cand = [w for i, w in enumerate(ws) if i >= 1 and len(w) >= 4 and ws[i - 1].lower() not in ("a", "an")]   # (no "an family")
        if not cand:
            return fam, T("t_repeat", s=s), dict(kind="exact", gold=[s])
        old = cand[ri(0, len(cand))]
        new = pick(rng, [w for w in W["include_words"] if w not in s.lower().split()], evaluation)
        return fam, T(k, s=s, old=old, new=new), dict(kind="exact", gold=[re.sub(r"\b" + old + r"\b", new, s)], wrong=[s])
    if fam == "know":
        for _ in range(20):
            x = pick(rng, B["know"], evaluation, key=lambda x: x["q"])
            if x["q"] not in used:
                break
        used.add(x["q"])
        gold = [x["a"]] + list(x.get("alt", ()))
        isnum = re.fullmatch(r"\d+", str(x["a"])) is not None
        return fam, x["q"], (dict(kind="num", gold=[int(x["a"])]) if isnum else dict(kind="short", gold=gold))
    if fam == "write":
        x = pick(rng, B["write"], evaluation, key=lambda x: x["prompt"])
        return fam, x["prompt"], dict(kind="free", topic=x["topic"], prompt=x["prompt"])
    line = pick(rng, B["smalltalk"], evaluation)
    return fam, line, dict(kind="ack", accept=B["smalltalk_accept"][line]["accept"], st=B["smalltalk_accept"][line]["type"])


def _fill(text, slots):
    for k, v in slots.items():
        if str(v)[:1].lower() in "aeiou":                          # ("a {job}" with "accountant": "an accountant")
            text = re.sub(r"\b([Aa]) (\{" + k + r"\})", r"\1n \2", text)
        text = text.replace("{" + k + "}", str(v))
    return text


def _files(rng, evaluation):
    """A few small files for the sandbox and what can be asked about them."""
    W = bank()["words"]
    stems = [W["file_stems"][i] for i in rng.choice(len(W["file_stems"]), 3, replace=False)]
    keys = [W["setting_keys"][i] for i in rng.choice(len(W["setting_keys"]), int(rng.integers(4, 7)), replace=False)]
    th = W["themes"][list(W["themes"])[int(rng.integers(len(W["themes"])))]]
    vals = [str(int(rng.integers(10, 9999))) if rng.random() < 0.5 else th[int(rng.integers(len(th)))] + str(int(rng.integers(10, 99))) for _ in keys]
    sents = [W["sentences"][i] for i in rng.choice(len(W["sentences"]), 9, replace=False)]
    a, b = int(rng.integers(3, 6)), int(rng.integers(2, 5))
    files = {stems[0] + ".ini": "".join(f"{k} = {v}\n" for k, v in zip(keys, vals)),
             stems[1] + ".txt": "".join(s + "\n" for s in sents[:a]), stems[2] + ".txt": "".join(s + "\n" for s in sents[a:a + b])}
    return dict(files=files, ini=stems[0] + ".ini", keys=keys, vals=vals, texts=[stems[1] + ".txt", stems[2] + ".txt"])


def _file_q(rng, F):
    files = F["files"]
    k = ["f_value", "f_value", "f_lines", "f_first", "f_last", "f_which", "f_count_files", "f_line_n"][int(rng.integers(8))]
    f = F["texts"][int(rng.integers(2))]
    lines = files[f].splitlines()
    if k == "f_value":
        i = int(rng.integers(len(F["keys"])))
        v = F["vals"][i]
        c = dict(kind="num", gold=[int(v)], wrong=[x for x in F["vals"] if x != v and x.isdigit()]) if v.isdigit() else dict(kind="short", gold=[v], wrong=[x for x in F["vals"] if x != v])
        return k, dict(key=F["keys"][i], file=F["ini"]), c
    if k == "f_lines":
        return k, dict(file=f), dict(kind="num", gold=[len(lines)])
    if k in ("f_first", "f_last", "f_line_n"):
        i = 0 if k == "f_first" else len(lines) - 1 if k == "f_last" else int(rng.integers(len(lines)))
        return k, dict(file=f, n=i + 1), dict(kind="exact", gold=[lines[i].rstrip(".")], wrong=[l.rstrip(".") for l in lines if l != lines[i]])
    if k == "f_count_files":
        return k, {}, dict(kind="num", gold=[len(files)])
    other = files[[x for x in F["texts"] if x != f][0]].lower()
    cand = [w for w in re.findall(r"[a-z]+", files[f].lower()) if len(w) >= 5 and w not in other and not any(w in n for n in files)]
    if not cand:
        return "f_lines", dict(file=f), dict(kind="num", gold=[len(lines)])
    return k, dict(word=cand[int(rng.integers(len(cand)))]), dict(kind="short", gold=[f], wrong=[x for x in files if x != f])


# ------------------------------------------------------------------ a conversation
PLAN = {1: ((1, 2), (0.6, 0.4, 0.0, 0.0)), 2: ((2, 3), (0.3, 0.6, 0.1, 0.0)), 3: ((3, 4), (0.1, 0.5, 0.4, 0.0)),
        4: ((4, 5), (0.0, 0.4, 0.4, 0.2)), 5: ((5, 6), (0.0, 0.2, 0.5, 0.3))}      # level: (turns, P(0..3 requirements on a turn))


def own_reqs(rng, turn, k, evaluation, busy, taken):
    """k requirements for the turn that go with its content and with each other (busy: groups the standing rules hold)."""
    kind = turn["content"]["kind"]
    names = [n for n, (g, kinds) in REQS.items() if kind in kinds and not (g & busy) and (n != "max_cmds" or turn["tool"])]
    g = turn["content"].get("gold", [0])[0]
    if kind == "num" and not (float(g) == int(float(g)) and 0 <= float(g) <= 999):
        names = [n for n in names if n != "words_num"]              # (only small whole numbers are asked for in words)
    out, groups = [], set(busy)
    w = np.array([3.0 if len(REQS[n][1]) <= 3 and n != "avoid" else 1.0 for n in names])   # (the requirements special to this kind of answer come up more)
    for i in (rng.choice(len(names), len(names), replace=False, p=w / w.sum()) if names else ()):
        if len(out) >= k:
            break
        n = names[i]
        if REQS[n][0] & groups or (n == "max_cmds" and rng.random() < 0.5):
            continue
        out.append(make_req(rng, n, kind, evaluation, taken=taken))
        groups |= REQS[n][0]
    return out


def solvable(turn):
    """The reference reply passes, and no forced text breaks a rule (free writing: nothing to test)."""
    ref = reference(turn)
    return ref is None or check_turn(turn, ref)[0]


def conversation(seed, level, evaluation=False):
    B, Q = bank(), bank()["q"]
    rng = np.random.default_rng([int(seed), int(level), 11])
    (lo, hi), preq = PLAN[int(level)]
    n_turns = int(rng.integers(lo, hi + 1))
    tool = bool(rng.random() < 0.5)
    F = _files(rng, evaluation) if tool and rng.random() < 0.6 else None
    thread = ["people", "products", "list", "read", None][int(rng.choice(5, p=[0.2, 0.15, 0.2, 0.2, 0.25]))]
    T = lambda k, **s: _fill(pick(rng, Q[k], evaluation), s)
    data = shown = None
    used, facts, fact_vals = set(), [], []
    standing, st_at, rv_at = None, -1, -1
    if level >= 3 and n_turns >= 2 and rng.random() < 0.6:
        st_at = int(rng.integers(0, n_turns - 1))
        if level >= 4 and rng.random() < 0.5 and st_at + 2 < n_turns:
            rv_at = int(rng.integers(st_at + 2, n_turns))
    turns, prev = [], None
    for i in range(n_turns):
        if i == rv_at:
            standing_now, revoke = None, standing
        else:
            standing_now, revoke = standing, None
        snap = (list(facts), list(fact_vals), copy.deepcopy(data), shown)
        for attempt in range(12):
            facts, fact_vals, data, shown = list(snap[0]), list(snap[1]), copy.deepcopy(snap[2]), snap[3]   # (a try that is dropped leaves nothing behind)
            turn = dict(tool=False)
            r = rng.random()
            lead = ""
            if facts and facts[0][2] < i and (r < 0.5 or i == n_turns - 1):                                  # ask for a fact told earlier
                m, v, _ = facts.pop(0)
                turn.update(family="memory", content=dict(kind="num" if m["type"] == "number" else "short", gold=[v], wrong=[x for x in fact_vals if x != v]))
                text = pick(rng, m["ask"], evaluation)
            elif r < 0.12 and i < n_turns - 1 and len(facts) < 2:                       # tell a fact
                m = pick(rng, B["memory"], evaluation, key=lambda x: x["id"])
                W = B["words"]
                v = (pick(rng, W["first_names"], evaluation) if m["type"] == "name" else pick(rng, W["colours"], evaluation) if m["type"] == "colour" else
                     pick(rng, W["cities"], evaluation) if m["type"] == "city" else str(int(rng.integers(11, 9999))) if m["type"] == "number" else
                     pick(rng, W["jobs"], evaluation) if m["type"] == "job" else pick(rng, W["items"], evaluation))
                if v in fact_vals:
                    continue
                facts.append((m, v, i)); fact_vals.append(v)
                turn.update(family="tell", content=dict(kind="ack", told=v))
                text = _fill(pick(rng, m["tell"], evaluation), dict(value=v))
            elif r < 0.20 and prev is not None and prev["content"]["kind"] in ("short", "num", "list", "exact") and prev["family"] != "again":
                turn.update(family="again", content=dict(prev["content"]), tool=False, again=True)   # the last answer again, in a new form
                text = None
            elif F is not None and r < 0.50:
                k, slots, c = _file_q(rng, F)
                turn.update(family="file", content=c, tool=True)
                text = T(k, **slots)
            elif thread is not None and r < 0.80:
                first = data is None
                if thread in ("people", "products"):
                    if first:
                        data = _table(rng, thread, evaluation)
                    k, slots, c = _table_q(rng, data, evaluation)
                    text = (T(thread + "_intro") + "\n" + data["text"] + "\n\n" if first else T("follow") + " " if rng.random() < 0.5 else "") + T(k, **slots)
                    turn.update(family=thread, content=c)
                elif thread == "list":
                    if first:
                        th = B["words"]["themes"][list(B["words"]["themes"])[int(rng.integers(len(B["words"]["themes"])))]]
                        data = [th[j] for j in rng.choice(len(th), int(rng.integers(4, 8)), replace=False)]
                        shown = ", ".join(data)
                    k, slots, c = _list_q(rng, data, shown)
                    text = ("" if first or rng.random() < 0.5 else T("l_follow") + " ") + T(k, list=shown, **slots)   # (the wording carries the list every time)
                    turn.update(family="list", content=c)
                else:
                    if first:
                        data = dict(pick(rng, B["read"], evaluation, key=lambda x: x["text"]), left=None)
                        data["left"] = list(rng.permutation(len(data["qa"])))
                    if not data["left"]:
                        continue
                    qa = data["qa"][int(data["left"].pop())]
                    text = (data["text"] + "\n\n" if first else "") + qa["q"]
                    turn.update(family="read", content=dict(kind="num", gold=[int(qa["a"])]) if re.fullmatch(r"\d+", qa["a"]) else dict(kind="short", gold=[qa["a"]]))
            else:
                fam, text, c = _single(rng, evaluation, used)
                turn.update(family=fam, content=c)
            # ---- requirements: the standing rule, a new one, the turn's own
            kind = turn["content"]["kind"]
            reqs, extra = [], []
            new_standing = None
            if i == st_at and standing is None:
                names = [n for n in STANDING if kind in REQS[n][1]]
                new_standing = make_req(rng, names[int(rng.integers(len(names)))], kind, evaluation, standing=True)
                standing_now = new_standing
            if standing_now is not None:
                if kind not in REQS[standing_now["name"]][1]:
                    continue                                                           # (this kind of answer cannot follow the rule: another turn)
                reqs.append(standing_now)
            busy = set().union(*[REQS[q["name"]][0] for q in reqs]) if reqs else set()
            if revoke is not None:
                busy = busy | REQS[revoke["name"]][0]              # (no new rule of the kind just lifted in the same message)
            taken = {q["params"].get("word") for q in reqs} | set(w.lower() for w in words(" ".join(map(str, turn["content"].get("gold", ())))))
            k_own = 0 if new_standing is not None else int(rng.choice(4, p=preq))   # (a new standing rule stands alone: no doubt which rule stays)
            if turn.get("again"):
                k_own = max(k_own, 1)
            own = own_reqs(rng, turn, k_own, evaluation, busy, taken)
            if turn.get("again"):
                if not own:
                    continue
                text = _fill(pick(rng, B["req"]["again"], evaluation), dict(rule=" ".join(q["text"] for q in own)))
                own_text = []
            else:
                own_text = [q["text"] for q in own]
            turn["reqs"] = reqs + own
            if not solvable(turn):
                continue
            parts = [text] + own_text
            if new_standing is not None:
                parts.append(_fill(pick(rng, B["req"]["standing"], evaluation), dict(rule=new_standing["text"])))
            if revoke is not None:
                parts.insert(0, _fill(pick(rng, B["req"]["revoke"], evaluation), dict(desc=_fill(DESC[revoke["name"]], revoke["params"]))))
            if len(parts) > 2 and rng.random() < 0.3:
                parts = [parts[1], parts[0]] + parts[2:]                                # (sometimes a requirement comes before the question)
            turn["user"] = " ".join(p if "\n" not in p else p + "\n" for p in parts).replace("\n ", "\n").strip()
            turn["ctx"] = turn["user"] + " " + (data["text"] if isinstance(data, dict) and "text" in data else "")
            if new_standing is not None:
                standing = new_standing
            if revoke is not None:
                standing = None
            turns.append(turn)
            prev = turn
            break
        else:
            break
    return dict(turns=turns, tool=tool, files=F["files"] if F else None, level=int(level), family="chat")


def render(conv, answers=False):
    """The conversation as text for the log: the user turns, what is checked, and (answers) a reply that passes."""
    out = []
    for i, t in enumerate(conv["turns"]):
        out.append(f"USER {i + 1}: {t['user']}")
        if answers:
            c = t["content"]
            out.append(f"  [{t['family']}; content: {c['kind']} {c.get('gold', c.get('topic', ''))}; requirements: {', '.join(q['name'] for q in t['reqs']) or 'none'}"
                       f"{'; shell needed' if t['tool'] else ''}]")
    return "\n".join(out)
