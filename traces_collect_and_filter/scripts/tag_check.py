# Compare tag_all.py output (--check token_traces.jsonl) with the exact path: fp32 layer-L embeddings (emb_layers) +
# the same probe in numpy, and the page's sentence rule on the displayed token pieces.
# usage: tag_check.py tagcheck/blocks/check.npz probe.npz token_traces.jsonl emb_layers labels/labels.json
import json, sys, numpy as np
out, probe, TT, EL, LAB = sys.argv[1:6]
z = np.load(out); pz = np.load(probe); cfg = json.loads(str(pz["meta"]))["cfg"]; L, thr = cfg.get("layer", 36), 0.8
M = np.load(f"{EL}/L{L:02d}.npy", mmap_mode="r"); IX = json.load(open(f"{EL}/index.json"))
W2 = pz["W2"]; S, h, OD = W2.shape; D = 2560; k = (OD // D - 1) // 2
gelu = lambda a: 0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a ** 3)))
def p_ref(idx):
    o, n = IX[str(idx)]; E = M[o:o + n].astype(np.float32); X = np.zeros((n, (2 * k + 1) * D), np.float32)
    for j, sh in enumerate(range(-k, k + 1)):
        q = np.arange(n) + sh; ok = (q >= 0) & (q < n); X[ok, j * D:(j + 1) * D] = E[q[ok]]
    ps = []
    for s in range(S):
        x = gelu(X @ W2[s].T + pz["b2"][s]) @ pz["W0b"][s].T + pz["b0b"][s]
        for l in range(pz["Wlb"].shape[1]):
            x = x + gelu(x @ pz["Wlb"][s, l].T + pz["blb"][s, l]) @ pz["Wla"][s, l].T + pz["bla"][s, l]
        ps.append(1 / (1 + np.exp(-(x @ pz["w"][s] + pz["b1"][s][0]))))
    return np.mean(ps, 0)
def spread(p, tok, nr):                                   # exact port of the page's JS spread()
    n = len(p); red = np.zeros(n, bool); B = [any(c in t for c in ".!?\n") for t in tok]
    lo = lambda q: 0 if q < nr else nr; hi = lambda q: nr if q < nr else n
    for s in range(n):
        if not p[s] > thr: continue
        red[s] = True; j = s - 1
        while j >= lo(s) and not B[j]: red[j] = True; j -= 1
        if not B[s]:
            for j in range(s + 1, hi(s)):
                red[j] = True
                if B[j]: break
    return red
tags = np.unpackbits(z["tag"])[:int(z["n_total"])].astype(bool)
row = {int(c): (int(o), int(n)) for c, o, n in zip(z["conv_id"], z["offset"], z["n_tok"])}
lab = json.load(open(LAB)); vf = cfg["val_frac"]
dp, tag_mis_ref, tag_mis_same, ntok, ntag_b, ntag_r, ids_bad = [], 0, 0, 0, 0, 0, 0
yv, pb, pr = [], [], []
for line in open(TT):
    t = json.loads(line); idx = t["idx"]; o, n = row[idx]
    pbf = z["p"][o:o + n].astype(np.float32); prf = p_ref(idx); tb = tags[o:o + n]
    ids_bad += int((z["ids"][o:o + n] != np.array(t["token_ids"], np.uint32)).any())
    dp.append(np.abs(pbf - prf)); ntok += n
    tag_mis_same += int((spread(pbf, t["tokens"], t["n_reason"]) != tb).sum())     # GPU rule == page rule (same p)
    tr = spread(prf, t["tokens"], t["n_reason"]); tag_mis_ref += int((tr != tb).sum()); ntag_b += int(tb.sum()); ntag_r += int(tr.sum())
    if np.random.default_rng(1000 + idx).random() < vf:
        y = np.full(n, -1); y[lab["neg"].get(str(idx), [])] = 0; y[lab["labels"].get(str(idx), [])] = 1; m = y >= 0
        yv.append(y[m]); pb.append(pbf[m]); pr.append(prf[m])
dp = np.concatenate(dp)
print(f"sequences {len(row)} tokens {ntok:,}; token ids differ in {ids_bad} sequences")
print(f"|p_bf16 - p_fp32|: mean {dp.mean():.4f} p99 {np.percentile(dp, 99):.4f} max {dp.max():.4f}")
print(f"tags: GPU sentence rule vs page rule on same p: {tag_mis_same} tokens differ")
print(f"tags bf16 vs exact fp32: {tag_mis_ref} of {ntok:,} tokens differ ({tag_mis_ref / ntok:.2%}); tagged {ntag_b / ntok:.2%} vs {ntag_r / ntok:.2%}")
yv, pb, pr = map(np.concatenate, (yv, pb, pr))
ba = lambda p: (((p > .5) & (yv == 1)).sum() / (yv == 1).sum() + ((p < .5) & (yv == 0)).sum() / (yv == 0).sum()) / 2
print(f"labeled validation tokens {len(yv):,}: balanced acc bf16 {ba(pb):.4f} vs fp32 {ba(pr):.4f}")
