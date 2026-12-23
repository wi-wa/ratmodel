"""Checks of the row packing (src/packing.py) on made-up documents with the lengths of the corpus: most fill a row,
some are many rows long, many are short. No corpus and no GPU (the corpus itself is checked by scripts/mix_check.py).

  python3 scripts/check_packing.py

The sequences cover every next-token target once; every row's segments sum to the row length; one pass places every
sequence once; a request beyond one pass is filled from a second, differently ordered pass; a request within one pass
gives the first rows of that pass; another seed gives other rows; pack_all (the held-out sets) keeps the order.
"""
import time
import numpy as np
from src.config import Config
from src.packing import sequences, pack, pack_passes, pack_all

T = Config().ctx
rng = np.random.default_rng(5)
lens = np.concatenate([np.full(20000, T + 1), rng.integers(2, 6 * T, 6000), rng.integers(2, 400, 14000)])
rng.shuffle(lens)
off = np.concatenate([[0], np.cumsum(lens)])
st, ln = sequences(off, T)
assert (ln >= 1).all() and (ln <= T).all() and ln.sum() == (np.diff(off) - 1).sum(), "the sequences do not cover every target once"
t0 = time.perf_counter()
s1, l1, p1 = pack(st, ln, np.random.default_rng(0).permutation(len(st)), T, 10 ** 9, seed=0)      # one whole pass
one, real = len(p1) - 1, s1 >= 0
assert (np.add.reduceat(l1, p1[:-1]) == T).all(), "a row does not sum to the row length"
assert len(np.unique(s1[real])) == real.sum() == len(st), "a sequence is used twice or left out"
print(f"{len(lens)} documents, {len(st)} sequences of at most {T} tokens; one pass is {one} rows, "
      f"{100 * l1[~real].sum() / (one * T):.3f}% padding ({time.perf_counter() - t0:.1f} s to pack)")
want = one + 3000
s2, l2, p2, per = pack_passes(st, ln, T, want, seed=0)
assert len(p2) - 1 == want and per == [one, 3000]
assert np.array_equal(p2[:one + 1], p1) and np.array_equal(s2[:p1[-1]], s1) and np.array_equal(l2[:p1[-1]], l1), "pass 0 differs"
b = s2[p1[-1]:]
assert len(np.unique(b[b >= 0])) == (b >= 0).sum(), "pass 1 uses a sequence twice"
assert not np.array_equal(b[b >= 0][:50], s1[real][:50]), "pass 1 starts with the rows of pass 0"
s3, l3, p3, per3 = pack_passes(st, ln, T, 5000, seed=0)
assert per3 == [5000] and np.array_equal(p3, p1[:5001]) and np.array_equal(s3, s1[:p1[5000]])
s4, _, p4, _ = pack_passes(st, ln, T, 200, seed=1)
assert not np.array_equal(s4[:p4[20]], s1[:p1[20]]), "another seed gives the same rows"
print("a second pass follows the first and is ordered differently; a request within one pass gives its first rows; another seed gives other rows")
hs, hl, hp = pack_all(st[:700], ln[:700], T)
assert (np.add.reduceat(hl, hp[:-1]) == T).all() and np.array_equal(hs[hs >= 0], st[:700]), "pack_all loses or reorders a sequence"
print(f"pack_all: 700 sequences in {len(hp) - 1} rows, in their order")
print("ok")
