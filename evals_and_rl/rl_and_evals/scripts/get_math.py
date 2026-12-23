"""MATH (Hendrycks et al.) -> math_train.jsonl (the train split, 7,500) and math500.jsonl (the MATH-500 test subset):
{problem, answer, level, type}; the train answers are the last \\boxed{} of the solutions."""
import io, json, os, sys, urllib.request
import pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rl.env import last_boxed

out = sys.argv[1]
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=120).read()
rows = []
for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
    t = pq.read_table(io.BytesIO(get(f"https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/{sub}/train-00000-of-00001.parquet")))
    for r in t.to_pylist():
        a = last_boxed(r["solution"])
        if a is not None:
            rows.append(dict(problem=r["problem"], answer=a, level=r["level"], type=r["type"]))
    print(sub, len(rows), flush=True)
with open(os.path.join(out, "math_train.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
t = [json.loads(l) for l in get("https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl").decode().splitlines() if l.strip()]
with open(os.path.join(out, "math500.jsonl"), "w") as f:
    for r in t:
        f.write(json.dumps(dict(problem=r["problem"], answer=r["answer"], level=r["level"], type=r["subject"])) + "\n")
print(len(rows), "train,", len(t), "test")
