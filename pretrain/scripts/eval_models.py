"""Bits per byte of public models on mix_v2's held-out set (the comparison for the user's loss-capability note).

The held-out documents are decoded back to text (our tokenizer is byte-level, so exactly). A conversation of the traces
is written as plain text with role lines; only the bytes of its text runs count, as in our own bits per byte (control
tokens have no bytes), while the model is scored on every token. A document longer than the model's context (at most
4,096 of its tokens) is cut into consecutive pieces that each start with empty context, as our packing does. The
headline weights the sets as stats.json's held_out_weights (bytes), like a run's val_bpb.
    python eval_models.py <corpus dir> <out dir> model [model ...]"""
import base64, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

corpus, out_dir, models = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out_dir, exist_ok=True)
spec = json.load(open(os.path.join(corpus, "tokenizer.json")))
stats = json.load(open(os.path.join(corpus, "stats.json")))
tok_bytes = [base64.b64decode(t) for t in spec["tokens"]]
name_of = {v: k for k, v in spec["special"].items()}
ROLE = {"<user>": "User: ", "<assistant>": "\nAssistant: ", "<think>": "<think>", "</think>": "</think>", "<end_of_turn>": ""}


def pieces(ids):
    """(text, counted) pieces of one document: its text runs (counted) and the role markers (not counted)."""
    out, run = [], []
    for i in ids:
        if i < len(tok_bytes):
            run.append(tok_bytes[i])
            continue
        if run:
            out.append((b"".join(run).decode("utf-8", "ignore"), True)); run = []
        n = name_of.get(int(i))
        if n and ROLE.get(n):
            out.append((ROLE[n], False))
    if run:
        out.append((b"".join(run).decode("utf-8", "ignore"), True))
    return out


sets = {}
v = np.fromfile(os.path.join(corpus, "val_tokens.bin"), dtype="<u2").reshape(-1, 4097)
sets["web"] = [pieces(r.tolist()) for r in v]
for s in stats["held_out_sets"]:
    a = np.fromfile(os.path.join(corpus, f"val_{s}_tokens.bin"), dtype="<u2"); o = np.load(os.path.join(corpus, f"val_{s}_offsets.npy"))
    sets[s] = [pieces(a[o[j]:o[j + 1]].tolist()) for j in range(len(o) - 1)]
w = {k: stats["held_out_weights"][k]["bytes"] for k in sets}
print({k: (len(d), sum(len(t.encode()) for doc in d for t, c in doc if c)) for k, d in sets.items()}, flush=True)

from transformers import AutoModelForCausalLM, AutoTokenizer
for name in models:
    out = os.path.join(out_dir, name.replace("/", "__") + ".json")
    if os.path.exists(out):
        print(open(out).read(), flush=True); continue
    t0 = time.time()
    try:
        tk = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda")
    except Exception as ex:                                  # noqa: BLE001
        print(f"{name}: cannot load ({type(ex).__name__}: {str(ex)[:200]})", flush=True); continue
    model.eval()
    ctx = min(4096, int(getattr(model.config, "max_position_embeddings", 4096) or 4096))
    start = tk.bos_token_id if tk.bos_token_id is not None else tk.eos_token_id
    res = {}
    with torch.no_grad():
        for s, docs in sets.items():
            bits = byts = ntok = 0.0
            for doc in docs:
                text = "".join(t for t, c in doc)
                byts += sum(len(t.encode()) for t, c in doc if c)
                ids = tk(text, add_special_tokens=False)["input_ids"]
                for a in range(0, len(ids), ctx - 1):
                    chunk = [start] + ids[a:a + ctx - 1]
                    x = torch.tensor([chunk], device="cuda")
                    logits = model(x).logits[0, :-1].float()
                    bits += F.cross_entropy(logits, x[0, 1:], reduction="sum").item() / math.log(2)
                    ntok += len(chunk) - 1
            res[s] = dict(bpb=bits / byts, bytes=byts, tokens=ntok)
    res["headline"] = sum(w[s] * res[s]["bpb"] for s in sets)
    res.update(model=name, context=ctx, seconds=round(time.time() - t0))
    json.dump(res, open(out, "w"), indent=1)
    print(f"{name}: headline {res['headline']:.4f} | " + " | ".join(f"{s} {res[s]['bpb']:.4f}" for s in sets) + f" | ctx {ctx}, {res['seconds']} s", flush=True)
    del model; torch.cuda.empty_cache()
    import shutil; shutil.rmtree(os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--" + name.replace("/", "--")), ignore_errors=True)
