"""Rank-r adapters (r = 1 by default) on the d x d matrices: W' = W + alpha * b a (b [d, r] over the outputs, zero at the
start; a [r, d] over the inputs, random; alpha = sqrt(d / r) unless given, so the size of a step does not grow with r). A looped layer has one matrix, so one adapter. The adapters are merged: the model's bf16 working
matrices are rewritten as bf16(W_fp32 + alpha * b a^T) from the fp32 originals, and both the sampler and the training
pass run on those. The training pass gives the full gradient G of each matrix (FastModel's accumulators), so
grad b = alpha * G a and grad a = alpha * G^T b. Adam (no weight decay) in fp32.

Adapted (cfg.d_model = d): every KDA layer's W_q, W_k, W_v (rows 0:d, d:2d, 2d:3d of kda_w) and W_o; every attention
layer's W_q (rows 0:d of w_qkv) and W_o. Not: the attention's W_k, W_v (d/4 x d), the experts, the router, the
embedding, the unembedding, gates and bottlenecks.
"""
import math
import torch


class Lora:
    def __init__(self, cfg, base, work, alpha=None, seed=0, lr=1e-3, betas=(0.9, 0.99), eps=1e-10, rank=1):
        """base: fp32 originals of kda_w, w_qkv, w_o; work: the dict holding the bf16 matrices the model runs on."""
        d = cfg.d_model
        self.base, self.work, self.d = base, work, d
        self.rank = rank
        self.alpha = alpha if alpha is not None else math.sqrt(d / rank)
        self.where = []                                            # (key, index, first row)
        for i, l in enumerate(cfg.kda_layers):
            self.where += [("kda_w", i, 0), ("kda_w", i, d), ("kda_w", i, 2 * d), ("w_o", l, 0)]
        for i, l in enumerate(cfg.gqa_layers):
            self.where += [("w_qkv", i, 0), ("w_o", l, 0)]
        n, dev = len(self.where), base["w_o"].device
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.a = (torch.randn(n, rank, d, generator=g) / math.sqrt(d)).to(dev)
        self.b = torch.zeros(n, d, rank, device=dev)
        self.lr, self.betas, self.eps, self.t = lr, betas, eps, 0
        self.m = [torch.zeros_like(x) for x in (self.a, self.b)]
        self.v = [torch.zeros_like(x) for x in (self.a, self.b)]

    def n_params(self):
        return self.a.numel() + self.b.numel()

    @torch.no_grad()
    def merge(self):
        """Write bf16(W + alpha b a^T) into the working matrices. Returns how many bf16 entries changed in this call
        and how many differ from the originals now."""
        changed = differ = 0
        for j, (key, i, r) in enumerate(self.where):
            W0 = self.base[key][i][r:r + self.d]
            new = (W0 + self.alpha * (self.b[j] @ self.a[j])).to(torch.bfloat16)
            tgt = self.work[key][i][r:r + self.d]
            changed += int((new != tgt).sum())
            differ += int((new != W0.to(torch.bfloat16)).sum())
            tgt.copy_(new)
        return changed, differ

    @torch.no_grad()
    def grads(self, acc):
        """acc: the model's fp32 gradient accumulators -> (grad a [n, r, d], grad b [n, d, r])."""
        ga, gb = torch.empty_like(self.a), torch.empty_like(self.b)
        for j, (key, i, r) in enumerate(self.where):
            G = acc[key][i][r:r + self.d]
            gb[j] = self.alpha * (G @ self.a[j].t())
            ga[j] = self.alpha * (self.b[j].t() @ G)
        return ga, gb

    @torch.no_grad()
    def step(self, ga, gb, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        b1, b2 = self.betas
        for p, g, m, v in ((self.a, ga, self.m[0], self.v[0]), (self.b, gb, self.m[1], self.v[1])):
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p.sub_(lr * (m / (1 - b1 ** self.t)) / ((v / (1 - b2 ** self.t)).sqrt() + self.eps))

    def state(self):
        return dict(a=self.a.cpu(), b=self.b.cpu(), m=[x.cpu() for x in self.m], v=[x.cpu() for x in self.v], t=self.t,
                    alpha=self.alpha, where=self.where)

    def load(self, st):
        dev = self.a.device
        if st["a"].dim() == 2:                                     # saved before ranks: [n, d]
            st = dict(st, a=st["a"][:, None], b=st["b"][:, :, None], m=[st["m"][0][:, None], st["m"][1][:, :, None]],
                      v=[st["v"][0][:, None], st["v"][1][:, :, None]])
        assert st["a"].shape == self.a.shape, "the saved adapter has another rank"
        self.a, self.b, self.t = st["a"].to(dev), st["b"].to(dev), st["t"]
        self.m, self.v = [x.to(dev) for x in st["m"]], [x.to(dev) for x in st["v"]]
