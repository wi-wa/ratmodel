"""taskenv_test.py: TaskEnv end to end without a model: for every family at levels 1 and 5, one rollout that runs the
reference solution through a tool call and one that does nothing; rewards must be 1 and 0."""
import json, time
from rl import tasks as T
from rl.env import TaskEnv

env = TaskEnv(warm=64)
env.reset(True)
rows, key, pend = [], 0, []
for f in T.FAMILIES:
    for lv in (1, 5):
        t = T.task(f, lv, 3)
        p = dict(task=t)
        for solve in (True, False):
            key += 1
            cmd = t["solution"] if solve else "ls"
            text = "x</think>\n <tool>" + json.dumps(dict(name="shell", arguments=dict(command=cmd))) + "</tool>"
            pend.append((key, p, solve, env.turn_end(p, text, key)))
outs = {}
t0 = time.time()
while len(outs) < len(pend) and time.time() - t0 < 60:
    for key, p, solve, pe in pend:
        if key not in outs:
            r = pe.ready()
            if r is not None:
                outs[key] = r
    time.sleep(0.01)
bad = 0
for key, p, solve, pe in pend:
    env.close(key)
env.collect()
for key, p, solve, pe in pend:
    t = p["task"]
    o = outs[key] if isinstance(outs[key], str) else ""
    if t["kind"] == "answer":
        fed = pe.text if hasattr(pe, "text") else ""
        ans = ", ".join(t["answer"]) if isinstance(t["answer"], list) else t["answer"]
        final = "y</think>\n \\boxed{" + (ans if solve else "nothing") + "}"
    else:
        final = "y</think>\n \\boxed{done}"
    r = env.reward(p, final, True, key)
    ok = r == (1.0 if solve else 0.0)
    bad += not ok
    if not ok:
        print("FAIL", t["family"], t["level"], "solve" if solve else "nothing", r)
print(len(pend), "rollouts,", bad, "wrong rewards; unchecked", env.n_unchecked, "; tool counts", getattr(env, "n_ok", None))
env.pool.shutdown()
