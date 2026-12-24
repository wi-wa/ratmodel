"""Render check: our sft.py renderer against mwdf's chat_template._segments (text and trained text, as strings)."""
import ast, json, random, sys, types, importlib.util, numpy as np
M = "/data/students/wiwal2741/experiments/mwdf"
spec_ct = importlib.util.spec_from_file_location("ct", M + "/src/lm/chat_template.py"); ct = importlib.util.module_from_spec(spec_ct); spec_ct.loader.exec_module(ct)
src = open(M + "/scripts/train/sft.py").read(); tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "with_reasoning")
ns = {"Any": object, "Sequence": list}; exec("from typing import Any, Sequence\n" + ast.get_source_segment(src, fn), ns); with_reasoning = ns["with_reasoning"]
# our renderer, without running sft.py's main part
code = open("scripts/sft.py").read()
head = code[:code.index("ap = argparse.ArgumentParser()")]
body = code[code.index("def is_identity"):code.index("t1 = time.perf_counter()\nrows_in")]
g = {}; exec(head, g)
spec = json.load(open("/data/students/wiwal2741/experiments/pretrain/data/mix_v2_tok32k/tokenizer.json"))
S = g["S"]; tok = S.Tokenizer(spec); g.update(tok=tok, SP=tok.special, BOS=tok.bos, EOS=tok.eos, EOT=tok.special["<end_of_turn>"], np=np)
g["enc"] = lambda s: np.array(tok.enc.encode_ordinary(s), dtype=np.int32) if s else np.zeros(0, np.int32)
g.update(SEP=g["enc"]("\n"), SEP_THINK=g["enc"]("\n think "), AFTER="\n ")
exec(body, g); Conv = g["Conv"]
names = {k: k for k in tok.special}
rows = [json.loads(l) for l in open(M + "/data/sft_data/sft_train.jsonl")]
rng = random.Random(0); bad = 0; n = 0; kinds = set()
for r in rng.sample(rows, 3000) + [x for x in rows if sum(m["role"] == "user" for m in x["messages"]) > 2][:300]:
    c = Conv(r["messages"])
    shown = [rng.random() < 0.7 for _ in range(c.n_reason)]
    ids, tr = c.render(shown)
    mine, mine_tr = tok.decode(ids[:-1].tolist()), tok.decode(ids[:-1][tr[:-1] == 1].tolist())   # (without the end-of-text)
    it = iter(shown)
    shown_all = [next(it) if "reasoning" in m else False for m in r["messages"] if m["role"] == "assistant"]
    segs = ct._segments(names, with_reasoning(r["messages"], shown_all), None)
    ref = "".join(v if isinstance(v, str) else v for v, _ in segs)
    ref_tr = "".join(v for v, t in segs if t)
    n += 1
    if (mine, mine_tr) != (ref, ref_tr):
        bad += 1
        if bad <= 2: print("DIFF", repr(mine[:300]), "\n    ", repr(ref[:300]), "\n trained:", repr(mine_tr[:200]), "\n    ", repr(ref_tr[:200]))
    kinds.add((c.n_reason > 0, any(shown)))
print(f"{n} conversations compared, {bad} differ; cases {sorted(kinds)}")
