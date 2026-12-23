# Hidden states of all 36 layers for every token of token_traces.jsonl (reasoning + answer), one file per layer:
#   OUT/L01.npy .. OUT/L36.npy  float16 [T_total, 2560], rows in token_traces order; OUT/index.json {idx: [row0, n]}.
# Layer t = 1..35: residual stream after decoder block t (forward hooks). Layer 36: after the final norm = the input
# to lm_head (same as the old emb/ files). Input = [BOS] + reasoning + [</ifm|think>] + answer; BOS and </ifm|think>
# rows dropped, so row row0 + k <-> token_ids[k]. Model in fp32 (no tf32): rows don't depend on what follows.
import json, os, sys, numpy as np, torch
from transformers import AutoModelForCausalLM
M, TT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
THINK_END = 250030
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
model = AutoModelForCausalLM.from_pretrained(M, trust_remote_code=True, dtype=torch.float32).cuda().eval()
bos, NL = model.config.bos_token_id, model.config.num_hidden_layers
traces = [json.loads(l) for l in open(TT)]
T = sum(len(t["token_ids"]) for t in traces); D = model.config.hidden_size
os.makedirs(OUT, exist_ok=True)
mm = [np.lib.format.open_memmap(f"{OUT}/L{l:02d}.tmp.npy", mode="w+", dtype=np.float16, shape=(T, D)) for l in range(1, NL + 1)]
cap = {}
for i, layer in enumerate(model.model.layers[:NL - 1]):
    layer.register_forward_hook(lambda mod, inp, out, i=i: cap.__setitem__(i, out[0] if isinstance(out, tuple) else out))
index, row = {}, 0
with torch.no_grad():
    for t in traces:
        nr = t["n_reason"]; n = len(t["token_ids"])
        seq = [bos] + t["token_ids"][:nr] + ([THINK_END] + t["token_ids"][nr:] if nr < n else [])
        keep = torch.tensor([i for i in range(len(seq)) if i != 0 and i != nr + 1], device="cuda")
        cap.clear()
        last = model.model(input_ids=torch.tensor([seq], device="cuda")).last_hidden_state[0]
        hs = [cap[i][0] for i in range(NL - 1)] + [last]
        for l, h in enumerate(hs):
            h = h[keep].cpu().numpy()
            assert h.shape == (n, D) and np.isfinite(h).all() and np.abs(h).max() < 6e4, (t["idx"], l + 1, np.abs(h).max())
            mm[l][row:row + n] = h.astype(np.float16)
        index[t["idx"]] = [row, n]; row += n
        if len(index) % 50 == 0:
            print(len(index), "traces", flush=True)
for l, m in enumerate(mm):
    m.flush(); del m
    os.replace(f"{OUT}/L{l + 1:02d}.tmp.npy", f"{OUT}/L{l + 1:02d}.npy")
json.dump(index, open(f"{OUT}/index.json", "w"))
print("done", len(index), "traces", T, "rows")
