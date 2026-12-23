# Layer-12 hidden states (residual stream after decoder block 12, = old emb_layers/L12) for every token of a
# token_traces-format jsonl: OUT/L12.npy float16 [T_total, 2560] in file order + OUT/index.json {idx: [row0, n]}.
# Input = [BOS] + reasoning + [</ifm|think>] + answer; BOS and </ifm|think> rows dropped (row row0 + k <-> token_ids[k]).
# Model in fp32 (no tf32), cut after block 12 (identical to the full model's hook output there).
import json, os, sys, numpy as np, torch
from transformers import AutoModelForCausalLM
M, TT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LAYER, THINK_END = 12, 250030
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
model = AutoModelForCausalLM.from_pretrained(M, trust_remote_code=True, dtype=torch.float32)
base = model.model; base.layers = torch.nn.ModuleList(list(base.layers)[:LAYER]); base.config.num_hidden_layers = LAYER
base.norm = torch.nn.Identity(); del model.lm_head
base = base.cuda().eval(); bos = model.config.bos_token_id
traces = [json.loads(l) for l in open(TT)]
T = sum(len(t["token_ids"]) for t in traces); D = base.config.hidden_size
os.makedirs(OUT, exist_ok=True)
mm = np.lib.format.open_memmap(f"{OUT}/L12.tmp.npy", mode="w+", dtype=np.float16, shape=(T, D))
index, row = {}, 0
with torch.no_grad():
    for t in traces:
        nr = t["n_reason"]; n = len(t["token_ids"])
        seq = [bos] + t["token_ids"][:nr] + ([THINK_END] + t["token_ids"][nr:] if nr < n else [])
        keep = torch.tensor([i for i in range(len(seq)) if i != 0 and i != nr + 1], device="cuda")
        h = base(input_ids=torch.tensor([seq], device="cuda"), use_cache=False).last_hidden_state[0][keep].cpu().numpy()
        assert h.shape == (n, D) and np.isfinite(h).all() and np.abs(h).max() < 6e4, (t["idx"], np.abs(h).max())
        mm[row:row + n] = h.astype(np.float16); index[t["idx"]] = [row, n]; row += n
        if len(index) % 50 == 0: print(len(index), "traces", flush=True)
mm.flush(); del mm
os.replace(f"{OUT}/L12.tmp.npy", f"{OUT}/L12.npy"); json.dump(index, open(f"{OUT}/index.json", "w"))
print("done", len(index), "traces", T, "rows")
