"""steps.py <corpus> <T> <doc_mask 0|1> <rows per step>: the rows of one pass over a corpus as train.py packs it (with
train_repeats.npy), and the steps they make."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.packing import sequences, pack_passes
d, T, dm, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
off = np.load(os.path.join(d, "train_offsets.npy"))
rf = os.path.join(d, "train_repeats.npy")
if os.path.exists(rf):
    st, ln, rep = sequences(off, T, np.load(rf))
else:
    (st, ln), rep = sequences(off, T), None
pl = (ln + 15) // 16 * 16 if dm else ln
want = int((pl * (rep if rep is not None else 1)).sum() // T) + 10 * B
t = time.time()
s, l, p, per = pack_passes(st, pl, T, want, seed=0, repeats=rep)
rows = per[0]
pad = int(l[s < 0][:p[rows]].sum()) if False else int(l[:p[rows]][s[:p[rows]] < 0].sum())
print(f"{os.path.basename(d)}: {len(st)} sequences, {int(rep.sum()) if rep is not None else len(st)} with passes; one pass = {rows} rows "
      f"= {rows // B} steps of {B} (+{rows % B} rows); padding {100 * pad / (rows * T):.2f}%; {time.time() - t:.0f} s", flush=True)
