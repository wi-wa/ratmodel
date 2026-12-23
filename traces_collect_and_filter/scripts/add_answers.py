# Adds each trace's answer (assistant content of the same turn) and question (the user message before it) to
# token_traces.jsonl, from the source dataset shards. Reasoning must re-tokenize to exactly the stored token_ids.
# New line: token_ids/tokens = reasoning + answer (each tokenized alone, no special tokens), n_reason = number of
# reasoning tokens (answer tokens start there), question = text (display only).
# usage: add_answers.py tokenizer.json token_traces.jsonl src_dir out.jsonl
import json, os, re, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]); TT, SRC, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
traces = [json.loads(l) for l in open(TT)]
want = {t["id"] for t in traces}
conv, pat = {}, re.compile(rb'^\{"id": (\d+),')
for f in sorted(os.listdir(SRC)):
    if not f.endswith(".jsonl"):
        continue
    for line in open(os.path.join(SRC, f), "rb"):
        m = pat.match(line)
        if m and int(m.group(1)) in want:
            d = json.loads(line); conv[d["id"]] = d["conversations"]
    print(f, "found", len(conv), "of", len(want), flush=True)
assert len(conv) == len(want), want - set(conv)


def pieces(s):
    e = tok.encode(s, add_special_tokens=False)
    out, prev = [], 0
    for _, end in e.offsets:
        out.append(s[prev:end] if end > prev else ""); prev = max(prev, end)
    out[-1] += s[prev:]
    assert "".join(out) == s and len(out) == len(e.ids)
    return e.ids, out


with open(OUT, "w") as fo:
    for t in traces:
        c = conv[t["id"]]; m = c[t["turn"]]
        rid, _ = pieces(m["reasoning_content"])
        assert rid == t["token_ids"], ("reasoning mismatch", t["idx"])
        aid, ap = pieces(m["content"])
        q = c[t["turn"] - 1]
        assert m["role"] == "assistant" and q["role"] == "user", t["idx"]
        fo.write(json.dumps(dict(idx=t["idx"], id=t["id"], turn=t["turn"], n_reason=len(rid), token_ids=rid + aid,
                                 tokens=t["tokens"] + ap, question=q["content"]), ensure_ascii=False) + "\n")
print("wrote", len(traces))
