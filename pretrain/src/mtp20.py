"""The same multi-token head and CE reduction as the trainer.

Keep the shared weights as bf16 leaves. Exposing both outputs of the residual
norm preserves the order of the two gradient additions at that branch.
"""

import torch
from .fast_model import MTP
from .cuda20 import call


class HeadRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        assert x.ndim == 2 and x.shape[1] == 1280 and x.dtype == torch.bfloat16
        x = x.contiguous()
        y = torch.empty_like(x)
        r = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        call("head", "head_rms", x, None, y, r, x.shape[0], float(eps), None)
        ctx.save_for_backward(x, r)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, r = ctx.saved_tensors
        dx = torch.empty_like(x)
        call("head", "head_rms", x, dy.contiguous(), dx, r, x.shape[0], 0.0, None)
        return dx, None


class SkipRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[1] == 1280
        y = torch.empty_like(x)
        r = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        call("head", "head_rms", x, None, y, r, x.shape[0], float(eps), None)
        ctx.save_for_backward(x, r)
        return x, y

    @staticmethod
    def backward(ctx, ds, dy):
        x, r = ctx.saved_tensors
        dx = torch.empty_like(x)
        call("head", "head_rms", x, dy.contiguous(), dx, r, x.shape[0], 0.0, ds.contiguous())
        return dx, None


class HeadAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        assert x.ndim == 2 and x.shape[1] == 5120 and x.dtype == torch.bfloat16
        x = x.contiguous()
        y = x.new_empty((x.shape[0], 2560))
        call("head", "head_act", x, None, y, x.shape[0])
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        call("head", "head_act", x, dy.contiguous(), dx, x.shape[0])
        return dx


def ordered_sum(p):
    """Fold one 4096-position weight gradient at a time in bf16.

    Keeping the individual CUBLAS reductions and every bf16 addition is
    important. Summing in just two chunks changes the gradient measurably.
    """
    assert p.dtype == torch.bfloat16 and p.is_contiguous() and p[0].numel() % 8 == 0
    out = torch.empty_like(p[0])
    call("head", "series_sum", p, out, p.shape[0], out.numel() // 8)
    return out


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        # Keep both operands as views. No conversion to an imprecise workspace.
        dx = dy @ w
        parts = torch.bmm(dy.view(-1, 4096, dy.shape[-1]).mT, x.view(-1, 4096, x.shape[-1]))
        return dx, ordered_sum(parts)


def main_ce(logits, targets, loss):
    n = len(logits)
    assert logits.shape == (n, 32768) and logits.dtype == torch.bfloat16
    assert targets.dtype == torch.long and targets.shape == loss.shape == (n,)
    call("tokens", "main_ce", logits, targets, loss, n)


def embedding_grad(tokens, d):
    # Preserve the original 4096-token groups. Map each distinct (word, group)
    # to a row in that group, then differentiate all groups in a single call.
    n = len(tokens)
    assert n in (8192, 16384, 24576, 32768) and tokens.dtype == torch.long
    assert d.shape == (n, 1280) and d.dtype == torch.bfloat16
    table = torch.empty(32768, n // 4096, device=d.device, dtype=torch.int32)
    ids = torch.empty_like(tokens)
    call("tokens", "map_ids", tokens, table, ids, n)
    parts = torch.ops.aten.embedding_dense_backward(d.contiguous(), ids, n, -1, False)
    out = d.new_empty((32768, 1280))
    call("tokens", "merge", table, parts, out, n)
    return out


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, w):
        ctx.save_for_backward(t)
        return torch.nn.functional.embedding(t, w)

    @staticmethod
    def backward(ctx, d):
        (tokens,) = ctx.saved_tensors
        return None, embedding_grad(tokens, d)


def mtp(m, x, tgt, valid, dx, scale):
    eps = m.cfg.norm_eps
    params = {k: m.work[k].detach().requires_grad_() for k in MTP + ("lm_head", "wte")}
    second = torch.full_like(tgt, -100)
    second[:-1] = tgt[1:]
    second[~valid] = -100

    def rms(x):
        return HeadRMS.apply(x, eps)

    z = x.detach().requires_grad_()
    mm = Linear.apply
    e = rms(Gather.apply(tgt, params["wte"]))
    h = mm(torch.cat([rms(z), e], -1), params["mtp_in"][0])
    h, branch = SkipRMS.apply(h, eps)
    a = HeadAct.apply(mm(branch, params["mtp_gu"][0]))
    logits = mm(rms(h + mm(a, params["mtp_dn"][0])), params["lm_head"])
    loss = torch.empty(len(z), device=z.device)
    # Linear backward uses the inputs only. Store CE derivatives over the
    # logits. Keep the unweighted loss sums in the original 4096-token order.
    call("tokens", "mtp_ce", logits.detach(), second, loss, float(m.cfg.mtp_weight), len(z))
    logits.backward(logits.detach())
    dx.add_(z.grad)
    del logits
    for part in loss.split(4096):
        m.mtp_loss_sum += part.sum()
    m.mtp_tokens += int((second >= 0).sum())
    for k, w in params.items():
        # The destination selects fp32 opmath. Avoid a separate fp32 copy.
        m.acc[k].add_(w.grad.view_as(m.acc[k]), alpha=scale)
