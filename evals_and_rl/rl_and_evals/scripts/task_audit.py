"""task_audit.py make DIR family/level[,family/level..] SEEDS | score DIR
An outside solver's audit of rl/tasks.py. make: every task gets DIR/<id>/work (its files, as a rollout's sandbox starts)
and DIR/<id>/PROMPT.txt; what the scorer needs goes to DIR/.specs/<id>.json (not for the solver). The solver works in
work/ and writes the content of its \\boxed{} to DIR/<id>/ANSWER.txt. score: the trainer's own scoring of each task
(answer tasks: score_answer; state tasks: the checker run in work/)."""
import io, json, os, subprocess, sys, tarfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rl import tasks as T

cmd, D = sys.argv[1], os.path.abspath(sys.argv[2])
if cmd == "make":
    cells = [c.split("/") for c in sys.argv[3].split(",")] if sys.argv[3] != "all" else [(f, lv) for f in T.FAMILIES for lv in T.LEVELS]
    os.makedirs(os.path.join(D, ".specs"), exist_ok=True)
    for f, lv in cells:
        for seed in range(500, 500 + int(sys.argv[4])):
            t = T.task(f, int(lv), seed)
            i = f"{f}_L{lv}_s{seed}"
            w = os.path.join(D, i, "work")
            os.makedirs(w, exist_ok=True)
            tarfile.open(fileobj=io.BytesIO(T.tar_bytes(t["files"], t["meta"]))).extractall(w)
            open(os.path.join(D, i, "PROMPT.txt"), "w").write(t["prompt"].replace("/home/agent/work", w) + "\n")
            json.dump({k: v for k, v in t.items() if k not in ("files",)}, open(os.path.join(D, ".specs", i + ".json"), "w"), default=lambda b: None)
    print(len(os.listdir(os.path.join(D, ".specs"))), "tasks in", D)
else:
    tab = {}
    for fn in sorted(x for x in os.listdir(os.path.join(D, ".specs")) if x.endswith(".json")):
        i = fn[:-5]
        t = json.load(open(os.path.join(D, ".specs", fn)))
        w, a = os.path.join(D, i, "work"), os.path.join(D, i, "ANSWER.txt")
        ans = open(a).read().strip() if os.path.exists(a) else None
        if t["kind"] == "answer":
            if ans is not None:
                ans = ans.replace(w + "/", "/home/agent/work/")
            score = T.score_answer(t, ans)
        else:
            spec = os.path.join(D, ".specs", i + ".check")
            json.dump(t["check"], open(spec, "w"))
            o = subprocess.run([sys.executable, "-I", "-c", T.CHECKER.replace("/home/agent/work", w)], stdin=open(spec), cwd=w, capture_output=True, text=True, timeout=120)
            score = T.parse_score(o.stdout)
        k = (t["family"], t["level"])
        tab.setdefault(k, []).append(score)
        if score < 1:
            print(f"FAIL {i}: score {score:.2f}; answered {ans!r}; gold {t.get('answer', '(state task)')!r}")
    for k, v in sorted(tab.items()):
        print(f"{k[0]:10s} L{k[1]}  {sum(v) / len(v):.2f}  ({len(v)} tasks)")
