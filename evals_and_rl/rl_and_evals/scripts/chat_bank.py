"""Builds rl/chat_bank/bank.json (what rl/chat.py reads) from the files the Haiku agents wrote in rl/chat_bank/raw/:
checks every phrasing's placeholders, every reading answer's span, drops what fails and what the audits flagged
(rl/chat_bank/drop.json: {"texts": [...]} = phrasings, questions, passages or prompts to leave out).

    python3 scripts/chat_bank.py
"""
import json, os, re, sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl", "chat_bank")
rd = lambda n: json.load(open(os.path.join(D, "raw", n + ".json")))
drop = set(json.load(open(os.path.join(D, "drop.json")))["texts"]) if os.path.exists(os.path.join(D, "drop.json")) else set()
ok_text = lambda s: isinstance(s, str) and s.strip() and s not in drop and "<" not in s and ">" not in s and all(ord(c) < 127 for c in s)
slots = lambda s: sorted(re.findall(r"\{(\w+)\}", s))
REQ = dict(lower="", upper="", start="phrase", end="phrase", include="word", avoid="word", no_char="things", max_words="n", one_line="", sentences="n", ps="",
           max_cmds="n", standing="rule", revoke="desc", again="rule", only="", json="key", wrap="left right", last_line="label", two_dec="", words_num="",
           sep_comma="", sep_lines="", numbered="", bullets="", json_list="", sep_custom="sep", words_between="hi lo", n_bullets="n", n_paragraphs="n",
           n_lines="n", include_all="words", first_word="word")
QS = dict(people_intro="", products_intro="", p_city="name", p_age="name", p_job="name", p_pet="name", p_who_city="city", p_who_job="job", p_who_pet="pet",
          p_oldest="", p_youngest="", p_count_city="city", p_count_older="n", p_missing="name thing", g_colour="item", g_price="item", g_stock="item",
          g_which_colour="colour", g_cheapest="", g_priciest="", g_count_over="n", g_count_colour="colour", g_missing="item thing", follow="",
          l_intro="list", l_sort="list", l_reverse="list", l_nth="list ordinal", l_count="list", l_longest="list", l_shortest="list", l_alpha_first="list", l_last="list", l_starts="letter list",
          l_follow="", a_add="a b", a_sub="a b", a_mul="a b", a_div="a b", a_pct="n p", a_double="a", a_half="a", w_add="a b", w_sub="a b", w_mul="a b",
          w_div="a b", c_bigger="a b", c_smaller="a b", c_parity="a", c_alpha="x y", c_longer="x y", c_greater_yn="a b", c_div_yn="a b", t_upper="s",
          t_repeat="s", t_count="s", t_first="s", t_last="s", t_replace="new old s", f_value="file key", f_lines="file", f_first="file", f_last="file",
          f_which="word", f_count_files="", f_line_n="file n")
out, rep = {}, {}


def phr(src, spec, name):
    res = {}
    for k, want in spec.items():
        got = [s.strip() for s in src.get(k, []) if ok_text(s) and slots(s) == sorted(want.split())]
        res[k] = list(dict.fromkeys(got))
        rep[f"{name}.{k}"] = f"{len(res[k])}/{len(src.get(k, []))}"
        assert len(res[k]) >= 5, (k, src.get(k))
    return res


talk = rd("q_talk")
out["req"] = phr({**rd("req_a"), **rd("req_b")}, REQ, "req")
out["q"] = phr({**rd("q_records"), **rd("q_misc"), **talk["file_q"]}, QS, "q")
out["memory"] = [dict(id=m["id"], type=m["type"], tell=[t for t in m["tell"] if ok_text(t) and slots(t) == ["value"]], ask=[t for t in m["ask"] if ok_text(t) and not slots(t)])
                 for m in talk["memory"] if m.get("type") in ("name", "colour", "city", "number", "word", "job")]
out["memory"] = [m for m in out["memory"] if len(m["tell"]) >= 3 and len(m["ask"]) >= 3]
out["smalltalk"] = list(dict.fromkeys(s for s in talk["smalltalk"] if ok_text(s)))
out["missing_people"] = [s for s in talk["missing_people"] if ok_text(s)]
out["missing_products"] = [s for s in talk["missing_products"] if ok_text(s)]
W = rd("words")
alpha = lambda lst, lo=3, hi=12: list(dict.fromkeys(w for w in lst if isinstance(w, str) and re.fullmatch(r"[A-Za-z]+", w) and lo <= len(w) <= hi))
words = dict(themes={k: alpha([w.lower() for w in v]) for k, v in W["themes"].items()}, first_names=alpha(W["first_names"]), cities=alpha(W["cities"]),
             jobs=alpha(W["jobs"]), pets=alpha(W["pets"]), colours=alpha(W["colours"]), items=alpha(W["items"]),
             start_phrases=[s for s in dict.fromkeys(W["start_phrases"]) if ok_text(s) and "{" not in s and "\n" not in s],
             end_phrases=[s for s in dict.fromkeys(W["end_phrases"]) if ok_text(s) and "{" not in s and "\n" not in s],
             include_words=alpha([w.lower() for w in W["include_words"]], 4), avoid_words=alpha([w.lower() for w in W["avoid_words"]], 3),
             json_keys=[k for k in dict.fromkeys(W["json_keys"]) if re.fullmatch(r"[a-z_]+", k)], labels=[l for l in dict.fromkeys(W["labels"]) if re.fullmatch(r"[A-Za-z ]+:", l)],
             sentences=[s for s in dict.fromkeys(W["sentences"]) if re.fullmatch(r"[A-Z][a-z]*(?: [A-Za-z]+){5,11}\.", s) and len(set(s.lower().rstrip(".").split())) == len(s.split())],
             setting_keys=[k for k in dict.fromkeys(W["setting_keys"]) if re.fullmatch(r"[a-z_]+", k)], file_stems=alpha(W["file_stems"]))
words["themes"] = {k: v for k, v in words["themes"].items() if len(v) >= 15}
out["words"] = words
know, seen = [], set()
for n in (1, 2, 3, 4):
    for x in rd(f"know_{n}"):
        q, a = x.get("q", "").strip(), str(x.get("a", "")).strip()
        if ok_text(q) and a and len(a.split()) <= 3 and q.lower() not in seen and all(ord(c) < 127 for c in a):
            seen.add(q.lower())
            know.append(dict(q=q, a=a, alt=[str(y).strip() for y in x.get("alt", []) if str(y).strip() and str(y).strip().lower() != a.lower()]))
out["know"] = know
read = []
for n in (1, 2, 3, 4):
    for p in rd(f"read_{n}"):
        t = " ".join(p.get("text", "").split())
        qa = [dict(q=x["q"].strip(), a=x["a"].strip()) for x in p.get("qa", []) if ok_text(x.get("q")) and x.get("a") and t.count(x["a"].strip()) == 1
              and len(x["a"].split()) <= 3 and x["a"].strip().lower() not in x["q"].lower()]
        qa = [x for i, x in enumerate(qa) if all(x["a"].lower() not in y["a"].lower() and y["a"].lower() not in x["a"].lower() for y in qa[:i])]
        if ok_text(t) and 35 <= len(t.split()) <= 120 and len(qa) >= 2:
            read.append(dict(text=t, qa=qa))
out["read"] = read
out["write"] = [dict(prompt=x["prompt"].strip(), topic=alpha([w.lower() for w in x["topic"]], 3, 20)) for n in (1, 2) for x in rd(f"write_{n}")
                if ok_text(x.get("prompt")) and len(alpha([w.lower() for w in x.get("topic", [])], 3, 20)) >= 8]
vocab = set(w.lower() for n in (1, 2) for w in rd(f"vocab_{n}") if isinstance(w, str) and re.fullmatch(r"[A-Za-z]+", w))
texts = json.dumps([out[k] for k in ("req", "q", "memory", "smalltalk", "words", "know", "read", "write")])
vocab |= set(w.lower() for w in re.findall(r"[A-Za-z]+", texts))
out["vocab"] = sorted(vocab)
json.dump(out, open(os.path.join(D, "bank.json"), "w"))
short = {k: v for k, v in rep.items() if int(v.split("/")[0]) < int(v.split("/")[1])}
print("phrasings dropped (kept/written):", short)
print({k: (len(v) if not isinstance(v, dict) else sum(len(x) for x in v.values()) if k in ("req", "q") else {a: len(b) for a, b in v.items() if a != "themes"}) for k, v in out.items()})
print("themes", len(words["themes"]), "bank.json", os.path.getsize(os.path.join(D, "bank.json")) // 1024, "kB")
