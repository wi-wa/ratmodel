import numpy as np


def keep_mask(n, enc, tags):
    """Per character of a text: False if every token covering it is tagged (same rule as build_agentic_clean.py)."""
    keep = np.ones(n, bool)
    for (a, b), t in zip(enc.offsets, tags):
        if t: keep[a:b] = False
    for (a, b), t in zip(enc.offsets, tags):
        if not t: keep[a:b] = True
    return keep
