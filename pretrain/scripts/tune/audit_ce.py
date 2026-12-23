"""Instrument the independent control to separate the scalar loss reduction."""

import torch
import torch.nn.functional as F
from src import mtp20
import compare

ref = F.cross_entropy
launch = mtp20.call
cache = []
fast = []


@torch.no_grad()
def remember(logits, targets, ce):
    per = ref(logits, targets, ignore_index=-100, reduction="none")
    assert per.shape == (4096,)
    out = logits.bfloat16()
    observed = torch.empty_like(per)
    launch("tokens", "mtp_ce", out, targets, observed, 0.3, len(observed))
    assert torch.equal(observed, per)
    cache.append((per, ce.detach().clone()))
    if len(cache) == 72:
        ref_t = torch.zeros((), device="cuda")
        alt_t = ref_t.clone()
        for loss, total in cache[-64:]:
            ref_t += total
            alt_t += loss.sum()
        print(
            "reference inputs, ordered 64 group totals",
            float(ref_t),
            float(alt_t),
            "differing groups",
            sum(int(a.sum() != b) for a, b in cache[-64:]),
            flush=True,
        )


def traced(logits, targets, *a, **kw):
    ce = ref(logits, targets, *a, **kw)
    if logits.shape == (4096, 32768) and ce.ndim == 0:
        remember(logits, targets, ce)
    return ce


@torch.no_grad()
def measured(module, entry, *args):
    result = launch(module, entry, *args)
    if entry == "mtp_ce":
        loss = args[2]
        fast.extend(loss.clone().split(4096))
    return result


F.cross_entropy = traced
mtp20.call = measured
compare.measure()
print("reference, fast groups", len(cache), len(fast))
assert len(fast) == 64 and len(cache) == 136
a = cache[-128:-64]
b = cache[-64:]
assert all(torch.equal(i, k) and torch.equal(j, l) for (i, j), (k, l) in zip(a, b))


@torch.no_grad()
def study():
    original = torch.zeros((), device="cuda")
    alt = original.clone()
    new = original.clone()
    alternate = original.clone()
    mismatches, reductions = 0, 0
    for i, ((ref_per, ref_sum), per) in enumerate(zip(a, fast)):
        original += ref_sum
        alt += ref_per.sum()
        new += per.sum()
        nll = F.nll_loss(-per[:, None], torch.zeros_like(per, dtype=torch.long), reduction="sum")
        alternate += nll
        n = int((ref_per != per).sum())
        mismatches += n
        reductions += int(ref_sum != ref_per.sum())
        if n or ref_sum != ref_per.sum():
            print(
                "slice",
                i,
                "token deltas",
                n,
                "max err",
                float((ref_per - per).abs().max()),
                "mean sum err",
                float((per.sum() - ref_sum) / len(per)),
                "NLL sum err",
                float(nll - ref_sum),
            )
    print(
        "total original vs original .sum vs fast vs fast via nll",
        *[x.item() for x in (original, alt, new, alternate)],
    )
    print("total token deltas", mismatches, "reduction deltas", reductions)
    assert not mismatches and alt == new and original == alternate


study()
