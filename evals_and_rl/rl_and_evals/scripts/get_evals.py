"""Benchmark test sets -> <out>/<name>.jsonl for rl/evals.py (at most N problems each, random with seed 0):
math_l1..math_l5 (MATH test by level), gsm8k, mmlu, arc (ARC-Challenge), humaneval (all 164).
python3 scripts/get_evals.py OUT [N=512]"""
import io, json, os, random, sys, urllib.request
import pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 512
os.makedirs(out, exist_ok=True)
H = "https://huggingface.co/datasets/"
get = lambda u: urllib.request.urlopen(urllib.request.Request(H + u, headers={"User-Agent": "python"}), timeout=300).read()
table = lambda u: pq.read_table(io.BytesIO(get(u))).to_pylist()


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i); d = 0
    for k in range(j, len(s)):
        d += (s[k] == "{") - (s[k] == "}")
        if d == 0:
            return s[j + 1:k]


def save(name, rows):
    random.Random(0).shuffle(rows)
    rows = rows[:N]
    with open(os.path.join(out, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows), flush=True)


rows = []
for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
    for r in table(f"EleutherAI/hendrycks_math/resolve/main/{sub}/test-00000-of-00001.parquet"):
        a = last_boxed(r["solution"])
        if a is not None and r["level"].startswith("Level "):
            rows.append(dict(problem=r["problem"], answer=a, level=int(r["level"].split()[1]), type=r["type"]))
for lv in range(1, 6):
    save(f"math_l{lv}", [r for r in rows if r["level"] == lv])
save("gsm8k", [dict(problem=r["question"], answer=r["answer"].split("####")[-1].strip().replace(",", "")) for r in table("openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet")])
save("mmlu", [dict(problem=r["question"], options=list(r["choices"]), answer="ABCD"[r["answer"]], subject=r["subject"]) for r in table("cais/mmlu/resolve/main/all/test-00000-of-00001.parquet")])
arc = []
for r in table("allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet"):
    labels = list(r["choices"]["label"])
    arc.append(dict(problem=r["question"], options=list(r["choices"]["text"]), answer="ABCDEFGH"[labels.index(r["answerKey"])]))
save("arc", arc)
save("humaneval", [dict(problem=r["prompt"], test=r["test"], entry_point=r["entry_point"], answer=r["canonical_solution"], task_id=r["task_id"])
                   for r in table("openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet")])
