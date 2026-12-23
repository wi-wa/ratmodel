"""Rollouts -> the training pass's rows: every document (prompt + completion) whole within a row of T tokens, starting
at a multiple of 16 (FastModel.docs: KDA state and attention do not cross documents), rows grouped into micro-batches."""
import numpy as np
import torch


def pack(docs, T=4096, rows_per=16):
    """docs: list of (tokens int array [L], weight float array [L] (the weight of predicting token i; 0 where it is not
    trained), ref int array [L] (anything to find the position again, -1 where unused)).
    Yields per micro-batch numpy arrays tok, tgt [rows_per, T], w, ref [rows_per * T], rs uint8 [rows_per * T / 16]."""
    need = [(-(-(len(t) - 1) // 16) * 16, i) for i, (t, _, _) in enumerate(docs)]
    assert all(n <= T for n, _ in need), "a document is longer than a row"
    need.sort(reverse=True)
    rows, room = [], []                                          # first fit, longest first
    for n, i in need:
        for r in range(len(rows)):
            if room[r] >= n:
                rows[r].append(i); room[r] -= n
                break
        else:
            rows.append([i]); room.append(T - n)
        if len(rows) > 64:                                       # (keeps the search short: full rows leave the list's front)
            pass
    R = -(-len(rows) // rows_per) * rows_per
    for r0 in range(0, R, rows_per):
        tok, tgt = np.zeros((rows_per, T), np.int64), np.zeros((rows_per, T), np.int64)
        w, ref = np.zeros((rows_per, T), np.float32), np.full((rows_per, T), -1, np.int64)
        rs = np.zeros((rows_per, T // 16), np.uint8)
        rs[:, 0] = 1
        for j in range(rows_per):
            at = 0
            for i in (rows[r0 + j] if r0 + j < len(rows) else []):
                t, ww, rf = docs[i]
                n = len(t) - 1
                tok[j, at:at + n], tgt[j, at:at + n] = t[:-1], t[1:]
                w[j, at:at + n], ref[j, at:at + n] = ww[1:], rf[1:]
                rs[j, at // 16] = 1
                at += -(-n // 16) * 16
        yield tok, tgt, w.reshape(-1), ref.reshape(-1), rs.reshape(-1)


def docs_info(rs, T, dev):
    """FastModel.docs from the chunk flags of a micro-batch."""
    s = torch.from_numpy(rs).to(dev)
    pos = torch.nonzero(s).flatten().to(torch.int32) * 16
    cu = torch.cat([pos, torch.tensor([s.numel() * 16], dtype=torch.int32, device=dev)])
    return dict(rs=s, cu=cu, maxlen=int((cu[1:] - cu[:-1]).max()))
