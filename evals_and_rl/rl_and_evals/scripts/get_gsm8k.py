"""32 GSM8K training problems (random, seed 0) -> data/gsm8k_train32.jsonl {question, gold}."""
import json, random, sys
import pyarrow.parquet as pq
t = pq.read_table(sys.argv[1])
rows = list(zip(t.column("question").to_pylist(), t.column("answer").to_pylist()))
random.Random(0).shuffle(rows)
with open(sys.argv[2], "w") as f:
    for q, a in rows[:32]:
        f.write(json.dumps(dict(question=q, gold=float(a.split("####")[-1].strip().replace(",", "")))) + "\n")
print(len(rows), "problems in the split; wrote 32")
