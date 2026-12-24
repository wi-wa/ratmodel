import sys, numpy as np
sys.path.insert(0, ".")
from src.packing import sequences, pack_passes, pack_all
src = open("scripts/train.py").read()
i, j = src.index("def r16"), src.index("def table")
class C: doc_mask = True
cfg = C()
exec(src[i:j])
rng = np.random.default_rng(0)
T = 256
lens = rng.integers(2, 700, 300)
offsets = np.concatenate([[0], np.cumsum(lens)])
starts, lengths = sequences(offsets, T)
tab = unpad(pack_passes(starts, r16(lengths), T, 200, seed=0), starts, lengths)
s, l, p, doc = tab[:4]
for r in range(len(p) - 1):
    a, b = p[r], p[r + 1]
    assert l[a:b].sum() == T
    pos = np.cumsum(l[a:b]) - l[a:b]
    assert (pos[doc[a:b]] % 16 == 0).all() and doc[a]
    # every real segment is a full sequence
for st_, ln in zip(s[s >= 0], l[s >= 0]):
    k = np.searchsorted(starts, st_); assert starts[k] == st_ and lengths[k] == ln
print("rows", len(p) - 1, "real", (s >= 0).sum(), "pads", (~doc).sum(), "ok")
h = unpad(pack_all(starts, r16(lengths), T), starts, lengths)
assert sorted(h[0][h[0] >= 0].tolist()) == sorted(starts.tolist()); print("held ok", len(h[2]) - 1)
