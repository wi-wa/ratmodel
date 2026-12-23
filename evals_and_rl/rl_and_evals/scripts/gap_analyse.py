"""Where do the sampler and the trainer disagree? Reads the .npz of rl_train.py --gap_dump (one step's rollouts with the
log-probability each gave the sampled tokens) and prints the mean |gap| by position, row column, environment, turn,
confidence, rollout. python3 scripts/gap_analyse.py gap.npz tokenizer.json"""
import json, sys
import numpy as np

Z = np.load(sys.argv[1])
tok = json.load(open(sys.argv[2]))
sp = tok.get("special") or tok.get("special_tokens") or {}
T, L, forced = Z["tokens"], Z["length"], Z["forced"]
N, M = T.shape
n = int(Z["n"])
live = (np.arange(M)[None, :] < L[:, None]) & ~forced
d = np.where(live, Z["lp_trainer"] - Z["lp_sampler"], 0.0).astype(np.float64)
ad = np.abs(d)
ps = np.exp(Z["lp_sampler"].astype(np.float64))
pos = np.broadcast_to(np.arange(M)[None, :], (N, M))
env, eff = np.repeat(Z["env"], n), np.repeat(Z["effort"], n)
plen = np.repeat(Z["prompt_len"], n)
col = Z["row_col"][:, None] + pos                                  # the token's column in its training row
turn = np.cumsum(forced & ~np.concatenate([np.zeros((N, 1), bool), forced[:, :-1]], 1), 1)      # tool results seen so far
since = np.zeros((N, M), np.int64)                                 # generated tokens since the last fed token
run_ = np.zeros(N, np.int64)
for j in range(M):
    run_ = np.where(forced[:, j], 0, run_ + 1)
    since[:, j] = run_


def show(title, groups):
    print(f"\n{title}")
    print(f"  {'':28s} {'tokens':>10s} {'mean|gap|':>10s} {'signed':>9s} {'|gap|>1':>8s} {'share of all |gap|':>18s}")
    tot = ad[live].sum()
    for name, m in groups:
        m = m & live
        k = int(m.sum())
        if k:
            print(f"  {str(name):28s} {k:10d} {ad[m].mean():10.4f} {d[m].mean():+9.4f} {100 * (ad[m] > 1).mean():7.2f}% {100 * ad[m].sum() / tot:17.1f}%")


a = ad[live]
print(f"{sys.argv[1]}: {N} rollouts, {int(live.sum())} generated tokens; mean |gap| {a.mean():.4f}, signed {d[live].mean():+.4f}")
print("  quantiles of |gap|: " + ", ".join(f"{q}%: {np.quantile(a, q / 100):.4f}" for q in (50, 90, 99, 99.9, 99.99)) + f", max {a.max():.2f}")
srt = np.sort(a)[::-1]
print("  share of all |gap| in the largest " + ", ".join(f"{100 * f:g}% of tokens: {100 * srt[:max(int(f * len(a)), 1)].sum() / a.sum():.1f}%" for f in (0.0001, 0.001, 0.01, 0.1)))
rng = lambda x, e: [(f"{lo:g} to {hi:g}", (x >= lo) & (x < hi)) for lo, hi in zip(e[:-1], e[1:])]
show("By token index in the rollout", rng(pos, [0, 16, 64, 256, 1024, 2048, 3072, 4096]))
show("By position in the document (prompt + rollout)", rng(plen[:, None] + pos, [0, 256, 512, 1024, 2048, 3072, 4096, 5121]))
show("By column in the training row", rng(col, [0, 512, 1024, 2048, 3072, 4096, 5121]))
show("By where the document starts in its training row", [("at column 0", np.broadcast_to((Z["row_col"] - plen < 16)[:, None], (N, M))), ("later in the row", np.broadcast_to((Z["row_col"] - plen >= 16)[:, None], (N, M)))])
show("By environment", [(e, np.broadcast_to((env == e)[:, None], (N, M))) for e in sorted(set(env))])
show("By effort", [(e, np.broadcast_to((eff == e)[:, None], (N, M))) for e in sorted(set(eff))])
show("By tool results seen before the token", [(k, turn == k) for k in range(4)] + [("4+", turn >= 4)])
show("By generated tokens since the last tool result (rollouts with one)", [(nm, m & (turn > 0)) for nm, m in rng(since, [1, 2, 5, 17, 65, 257, 4097])])
show("By the sampler's probability of the token", [(f"{lo:g}-{hi:g}", (ps >= lo) & (ps < hi)) for lo, hi in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01))])
ent = Z["entropy"]
show("By the sampler's entropy at the token (nats)", rng(ent, [0, 0.01, 0.1, 0.5, 1, 2, 4, 20]))
show("By position modulo 16 in the document", [(k, (plen[:, None] + pos) % 16 == k) for k in (0, 1, 8, 15)])
ids = {k: v for k, v in sp.items() if k in ("</think>", "<think>", "<assistant>", "</tool>", "<tool>", "<end_of_turn>", "<tool_call>", "</tool_call>")}
show("By sampled token", [(k, T == v) for k, v in ids.items()] + [("any other", ~np.isin(T, list(ids.values())))])
if "</think>" in ids:
    after = np.cumsum(T == ids["</think>"], 1) - np.cumsum(T == ids.get("<think>", -1), 1) > 0
    after = np.concatenate([np.zeros((N, 1), bool), after[:, :-1]], 1)
    show("Reasoning vs after </think>", [("reasoning", ~after), ("after </think>", after)])

per = ad.sum(1) / np.maximum(live.sum(1), 1)
o = np.argsort(-ad.sum(1))
tot = ad.sum()
print("\nBy rollout: share of all |gap| in the worst " + ", ".join(f"{k} rollouts: {100 * ad[o[:k]].sum() / tot:.1f}%" for k in (1, 10, 30, 100, 300)) + f" (of {N})")
print("  per-rollout mean |gap| quantiles: " + ", ".join(f"{q}%: {np.quantile(per, q / 100):.4f}" for q in (10, 50, 90, 99)) + f", max {per.max():.3f}")
ended = L < M
print(f"  rollouts cut at the limit: mean |gap| {ad[~ended].sum() / max(live[~ended].sum(), 1):.4f}; ended: {ad[ended].sum() / max(live[ended].sum(), 1):.4f}")
print(f"  correlation of a rollout's mean |gap| with its length: {np.corrcoef(per, L)[0, 1]:+.3f}; with tool results fed: {np.corrcoef(per, forced.sum(1))[0, 1]:+.3f}")
print("\nThe ten worst rollouts, mean |gap| per 256 tokens along the rollout (F = fed tokens in the bucket):")
for r in o[:10]:
    parts = []
    for lo in range(0, int(L[r]), 256):
        m = live[r, lo:lo + 256]
        parts.append((f"{ad[r, lo:lo + 256][m].mean():.2f}" if m.any() else "-") + (f"F{int(forced[r, lo:lo + 256].sum())}" if forced[r, lo:lo + 256].any() else ""))
    big = np.nonzero(ad[r] > 3)[0]
    print(f"  rollout {r} [{env[r]}, {eff[r]}] length {L[r]}, prompt {plen[r]}, row column {Z['row_col'][r]}, mean {per[r]:.3f}; first |gap|>3 at {big[0] if len(big) else '-'}, {len(big)} such: " + " ".join(parts))
voc = tok.get("vocab") or tok.get("tokens")
big = np.argwhere((ad > 5) & live)
print(f"\n{len(big)} tokens with |gap| > 5; the first 25 by size: (rollout, index, sampler lp, trainer lp, since fed, token id, previous token id)")
for r, j in big[np.argsort(-ad[big[:, 0], big[:, 1]])][:25]:
    print(f"  {r:5d} {j:5d}  {Z['lp_sampler'][r, j]:8.3f} {Z['lp_trainer'][r, j]:8.3f}  since {since[r, j]:4d}  turn {turn[r, j]}  tok {T[r, j]}  prev {T[r, j - 1] if j else -1}  prev forced {bool(forced[r, j - 1]) if j else None}")
