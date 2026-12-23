# Final hidden state (after the last norm, i.e. exactly the input to lm_head) for every token of the traces in
# token_traces.jsonl (reasoning + answer) that have no emb file in OUT yet, until OUT holds N files.
# Input = [BOS] + reasoning ids + [</ifm|think>] + answer ids (the model's own reasoning/answer boundary); the BOS and
# </ifm|think> rows are dropped, so row k <-> token_ids[k]. Reasoning rows equal the reasoning-only run (causal model).
# Model runs in fp32 (bf16 rounding made rows depend ~3% on sequence length); output OUT/<idx:03d>.npy, float16 [len(token_ids), hidden].
import json, os, sys, numpy as np, torch
from transformers import AutoModelForCausalLM
M, TT, N, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
THINK_END = 250030                                    # '</ifm|think>'
os.makedirs(OUT, exist_ok=True)
model = AutoModelForCausalLM.from_pretrained(M, trust_remote_code=True, dtype=torch.float32).cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
bos = model.config.bos_token_id
have = {int(f[:3]) for f in os.listdir(OUT) if f.endswith('.npy')}
traces = [t for t in map(json.loads, open(TT)) if t['idx'] not in have][:max(0, N - len(have))]
print('new traces', len(traces), flush=True)
with torch.no_grad():
    for t in traces:
        nr = t.get('n_reason', len(t['token_ids']))
        seq = [bos] + t['token_ids'][:nr] + ([THINK_END] + t['token_ids'][nr:] if nr < len(t['token_ids']) else [])
        ids = torch.tensor([seq], device='cuda')
        h = model.model(input_ids=ids).last_hidden_state[0]
        if t is traces[0]:   # check: lm_head(h) reproduces the model's logits -> h is the pre-unembedding vector
            ref = model(input_ids=ids).logits[0].float()
            print('max |lm_head(h) - logits| =', (model.lm_head(h).float() - ref).abs().max().item(), 'logit scale', ref.abs().max().item())
        keep = [i for i in range(len(seq)) if i != 0 and i != nr + 1]
        h = h[keep].float().cpu().numpy()
        assert h.shape[0] == len(t['token_ids']) and np.isfinite(h).all() and np.abs(h).max() < 6e4
        np.save(f"{OUT}/{t['idx']:03d}.npy", h.astype(np.float16))
        print(t['idx'], h.shape, flush=True)
print('done')
