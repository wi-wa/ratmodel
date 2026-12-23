"""Training rows from documents.

Every next-token target of every document is scored once: a document is cut into sequences of at most `length` inputs
(adjacent sequences share one token), and each sequence starts with empty context. The model takes fixed
[rows, length] inputs, so whole sequences are packed back to back into rows (best fit, largest first); what is left at
the end of a row is padding that is masked out of the loss. In the corpus most documents are one sequence that fills
a row exactly; a long one (a LessWrong thread) is several sequences, and short ones (conversations) share rows.
"""
import bisect
import numpy as np


def sequences(offsets, length, doc_values=None):
    """(starts, lengths) of the sequences of the documents that `offsets` delimits; with doc_values (one per document)
    also that value for every sequence."""
    ntargets = np.diff(offsets) - 1
    windows = (ntargets + length - 1) // length
    ids = np.repeat(np.arange(len(ntargets)), windows)
    within = np.arange(len(ids)) - np.repeat(windows.cumsum() - windows, windows)
    starts = offsets[ids] + within * length
    lengths = np.minimum(length, offsets[ids + 1] - 1 - starts)
    if doc_values is not None:
        return starts.astype(np.int64), lengths.astype(np.int64), np.asarray(doc_values)[ids]
    return starts.astype(np.int64), lengths.astype(np.int64)


def pack(starts, lengths, order, T, n_rows, pool=4096, max_gap=8, seed=0):
    """Pack sequences (taken in `order`) into n_rows rows of T tokens.

    Returns segment tables: seg_start (token index of the segment's first input, -1 for padding), seg_len, and
    row_ptr (segments of row r are row_ptr[r]:row_ptr[r+1]). Every row's segment lengths sum to T.
    """
    rng = np.random.default_rng(seed)
    shortest = int(lengths.min()) if len(lengths) else 0   # a gap below the shortest sequence can never be filled: such
                                   # a row is finished at once (with one document per row: every row, in its own pool)
    done = []                      # finished rows: lists of sequence ids
    rems, rows, aged = [], [], []  # open rows sorted by remaining space; aged = carried over from the previous pool
    pos = 0
    while len(done) < n_rows and pos < len(order):
        ids = order[pos:pos + pool]
        pos += pool
        for s in ids[np.argsort(-lengths[ids], kind="stable")].tolist():
            n = int(lengths[s])
            i = bisect.bisect_left(rems, n)
            if i < len(rems):
                rem, row, old = rems.pop(i) - n, rows.pop(i), aged.pop(i)
                row.append(s)
            else:
                rem, row, old = T - n, [s], False
            j = bisect.bisect_left(rems, rem)
            rems.insert(j, rem); rows.insert(j, row); aged.insert(j, old)
        stay = [rems[k] > max_gap and rems[k] >= shortest and not aged[k] for k in range(len(rems))]
        keep = [k for k in range(len(rems)) if stay[k]]
        fin = [rows[k] for k in range(len(rems)) if not stay[k]]
        rems, rows, aged = [rems[k] for k in keep], [rows[k] for k in keep], [True] * len(keep)
        done += [fin[k] for k in rng.permutation(len(fin))]
    if pos >= len(order) and rows:                           # the end of the sequences: the rows still open are finished
        done += [rows[k] for k in rng.permutation(len(rows))]        # too (with one document per row there are none)
    done = done[:n_rows]
    seg_start, seg_len, row_ptr = [], [], [0]
    for row in done:
        used = 0
        for s in row:
            seg_start.append(int(starts[s])); seg_len.append(int(lengths[s])); used += int(lengths[s])
        if used < T:
            seg_start.append(-1); seg_len.append(T - used)
        row_ptr.append(len(seg_start))
    return (np.asarray(seg_start, dtype=np.int64), np.asarray(seg_len, dtype=np.int64),
            np.asarray(row_ptr, dtype=np.int64))


def pack_all(starts, lengths, T):
    """Every sequence, in the order given, into as many rows of T tokens as that takes: a sequence goes into the
    current row if it fits, else that row is padded and a new one begins. For held-out sets (nothing is left out,
    nothing depends on a seed). Returns the segment tables of pack()."""
    seg_start, seg_len, row_ptr, used = [], [], [0], 0
    for s, n in zip(starts.tolist(), lengths.tolist()):
        if used + n > T:
            seg_start.append(-1); seg_len.append(T - used)
            row_ptr.append(len(seg_start)); used = 0
        seg_start.append(s); seg_len.append(n); used += n
        if used == T:
            row_ptr.append(len(seg_start)); used = 0
    if used:
        seg_start.append(-1); seg_len.append(T - used)
        row_ptr.append(len(seg_start))
    return (np.asarray(seg_start, dtype=np.int64), np.asarray(seg_len, dtype=np.int64), np.asarray(row_ptr, dtype=np.int64))


PASS_SEED = 1_000_003      # the random order of pass p of a run with seed s comes from the seed s + p * PASS_SEED


def spread_order(repeats, rng):
    """One "pass" of a corpus whose documents have their own numbers of passes (train_repeats.npy, 23 Dec 2026): sequence
    s appears repeats[s] times; its j-th copy is placed at a random point of the j-th of repeats[s] equal parts of the
    pass, so every source is spread evenly over the whole pass and the copies of one sequence lie apart (each copy in
    its own shuffle and packing). Returns the order (sequence ids, with repeats) for pack()."""
    repeats = np.asarray(repeats, dtype=np.int64)
    ids = np.repeat(np.arange(len(repeats)), repeats)
    j = np.arange(len(ids)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    key = (j + rng.random(len(ids))) / np.repeat(np.maximum(repeats, 1), repeats)
    return ids[np.argsort(key, kind="stable")]


def pack_passes(starts, lengths, T, n_rows, seed=0, repeats=None):
    """Training rows for a run that may need more than one pass over the data: pass after pass, each a new random
    order of the sequences and a new packing, until n_rows rows exist. Pass 0 is pack() with the order of `seed`.
    repeats (per sequence, optional): a pass holds sequence s repeats[s] times (spread_order).

    Returns (seg_start, seg_len, row_ptr, rows of every pass)."""
    tabs, per_pass, got = [], [], 0
    while got < n_rows:
        ps = seed + len(tabs) * PASS_SEED
        if repeats is None:
            order = np.random.default_rng(ps).permutation(len(starts))
        else:
            order = spread_order(repeats, np.random.default_rng(ps))
        s, l, ptr = pack(starts, lengths, order, T, n_rows - got, seed=ps)
        if len(ptr) < 2:
            break
        tabs.append((s, l, ptr))
        per_pass.append(len(ptr) - 1)
        got += len(ptr) - 1
    seg_start = np.concatenate([t[0] for t in tabs])
    seg_len = np.concatenate([t[1] for t in tabs])
    shift = np.cumsum([0] + [len(t[0]) for t in tabs[:-1]])
    row_ptr = np.concatenate([np.zeros(1, dtype=np.int64)] + [t[2][1:] + o for t, o in zip(tabs, shift)])
    return seg_start, seg_len, row_ptr, per_pass
