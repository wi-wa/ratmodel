"""Round-trip audit of the chat environment (rl/chat.py) with an outside answerer (Haiku agents, see STATE.md).

    python3 scripts/chat_audit.py dump OUT_DIR --parts 6 --per 40     # OUT_DIR/part<i>.json: conversations, user side only
    python3 scripts/chat_audit.py score OUT_DIR                        # reads OUT_DIR/answers<i>.json, prints what failed

A part is {"conversations": [{"id", "tool", "files", "turns": [user text, ..]}]}; an answers file is {id: [reply per turn]}.
scoring reads OUT_DIR/spec.json (the full conversations as dumped).
The answerer sees only what the model would see (and the files' contents, as it has no shell); a reply the checker
calls wrong is either the answerer's mistake or an instruction the checker reads differently: the latter get fixed.
"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rl import chat

ap = argparse.ArgumentParser()
ap.add_argument("cmd"); ap.add_argument("dir"); ap.add_argument("--parts", type=int, default=6); ap.add_argument("--per", type=int, default=40)
ap.add_argument("--seed", type=int, default=500000); ap.add_argument("--show", type=int, default=400)
a = ap.parse_args()
conv = lambda i: chat.conversation(a.seed + i, 1 + i % 5, evaluation=i % 3 == 0)
if a.cmd == "dump":
    os.makedirs(a.dir, exist_ok=True)
    full = {}
    for p in range(a.parts):
        cs = []
        for i in range(p * a.per, (p + 1) * a.per):
            c = conv(i)
            cs.append(dict(id=str(i), tool=c["tool"], files=c["files"], turns=[t["user"] for t in c["turns"]]))
            full[str(i)] = c
        json.dump(dict(conversations=cs), open(os.path.join(a.dir, f"part{p}.json"), "w"), indent=1)
    json.dump(full, open(os.path.join(a.dir, "spec.json"), "w"))       # (what is checked: the answerer does not get this file)
    print("wrote", a.parts, "parts")
else:
    tot = collections.Counter(); why_n = collections.Counter(); shown = 0
    spec = json.load(open(os.path.join(a.dir, "spec.json")))
    for p in range(a.parts):
        f = os.path.join(a.dir, f"answers{p}.json")
        if not os.path.exists(f):
            continue
        for i, reps in json.load(open(f)).items():
            c = spec[i]
            for t, r in zip(c["turns"], reps):
                ok, why = chat.check_turn(t, str(r), 1 if t["tool"] else 0)
                tot["turns"] += 1; tot["right"] += ok
                tot["n:" + t["family"]] += 1; tot["ok:" + t["family"]] += ok
                for w in why:
                    why_n[w] += 1
                if not ok and shown < a.show:
                    shown += 1
                    print(f"--- conv {i} [{t['family']}] {why}\nUSER: {t['user']}\nGOLD: {t['content'].get('gold', t['content'].get('topic'))}  REQS: {[(q['name'], q['params']) for q in t['reqs']]}\nREPLY: {r!r}")
    print(dict(tot)); print(why_n.most_common())
