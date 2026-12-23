"""Exercise the normal batch loader over synthetic packed rows with short and long documents."""

from pathlib import Path
import ast, random
from types import SimpleNamespace
import numpy as np
import torch

torch.set_num_threads(4)
torch.manual_seed(755)
rng = random.Random(755)
dev = "cuda"
T = 8192
N = 192
ar_rows = torch.arange(128 * T, device=dev)
cfg = SimpleNamespace(mtp=True, doc_mask=False)
source = (Path(__file__).resolve().parents[1] / "train.py").read_text()
# Use the trainer definitions with no initialization, distributed
# processes, access to a corpus or optimizer steps.
for fn in ast.parse(source).body:
    if getattr(fn, "name", None) in ("HostTokens", "packed_batch", "table", "rank_batches"):
        exec(compile(ast.get_source_segment(source, fn), "train.py", "exec"))
tok_bytes = torch.randint(256, (32768,), device=dev)
data = HostTokens(torch.randint(32768, (4 * 1024 * 1024,), dtype=torch.int16), dev)
ptr = [0]
starts = []
lens = []
for i in range(N):
    pad = rng.randint(0, 16) if rng.randrange(3) == 0 else 0
    points = sorted(rng.sample(range(1, T - pad), rng.randrange(10))) + [T - pad]
    prev = 0
    for p in points:
        starts.append(rng.randrange(data.shape[0] - T))
        lens.append(p - prev)
        prev = p
    if pad:
        starts.append(-1)
        lens.append(pad)
    ptr.append(len(lens))
tab = tuple(map(np.asarray, (starts, lens, ptr)))
packed = dict(train=table(tab, data, trained=None))


def first(s, n):
    x, y, ma, nb = packed_batch("train", s, n)
    return x, y, ma, packed_batch.mtp_valid, nb


def original(s, n, k):
    return [first(s + offset, min(k, n - offset)) for offset in range(0, n, k)]


def check(s, n, k):
    sizes = [min(n - i, k) for i in range(0, n, k)]
    want = original(s, n, k)
    parts, nb = rank_batches(s, sizes)
    got = list(parts)
    assert len(got) == len(want)
    assert nb == sum(t[-1] for t in want)
    for x, y in zip(want, got):
        assert all(i.shape == j.shape and i.dtype == j.dtype and torch.equal(i, j) for i, j in zip(x[:-1], y))
        assert all(j.is_contiguous() for j in y)
        assert not y[3][-1]


for size in (32, 16, 31, 29, 1, 2, 3, 4):
    for start in (0, 13, 39, 91):
        check(start, size, 4)
print("packed rank rows matched")
