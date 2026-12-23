"""Batched decoding for evaluations: many prompts at once, a token per row per step, what every layer needs of the
earlier tokens kept (grouped-query attention: keys and values; KDA: the state and the last projections the convolution
reads). The maths of src/sample.py's Decoder (tested against the reference by scripts/check_sample.py), made fast:

  - bf16 weights and activations as in training (fp32: norms, depth mixes, router, KDA state, attention logits);
  - all prompts prefilled together (right-padded: a padding position leaves a KDA state as it is, and no real token
    attends to one);
  - the experts as two batched products over all experts at once (the always-on expert as one plain product);
  - the depth mixes with the finished blocks' normalised copies kept;
  - finished rows dropped from the batch (compact()).

scripts/check_fast_decode.py compares it with src/sample.py's Decoder on a real checkpoint.
"""
import math
import torch
import torch.nn.functional as F

from .ref_model import rope_tables, rms_norm, route, kda_inputs, kda_output, token_embedding, PRE, QUERY


class FastDecoder:
    def __init__(self, master, bias, cfg, B, max_len, act=torch.bfloat16):
        self.cfg, self.act, self.B, self.max_len = cfg, act, B, max_len
        m = master
        dev = m["wte"].device
        self.dev = dev
        cast = lambda t: t if t.dtype == act else t.to(act)
        self.w = {k: cast(m[k]) for k in ("wte", "lm_head", "w_qkv", "w_o", "kda_w", "kda_f2", "kda_g2", "w_gu", "w_d", "w_vg", "w_qg")
                  if k in m}
        self.m, self.bias = m, bias
        self.cos, self.sin = rope_tables(cfg, max_len, dev)
        self.gi = {l: i for i, l in enumerate(cfg.gqa_layers)}
        self.ki = {l: i for i, l in enumerate(cfg.kda_layers)}
        self.sched = cfg.schedule
        gp = [v for v, l in enumerate(self.sched) if not cfg.is_kda(l)]
        kp = [v for v, l in enumerate(self.sched) if cfg.is_kda(l)]
        self.gvi, self.kvi = {v: i for i, v in enumerate(gp)}, {v: i for i, v in enumerate(kp)}
        Hk, D, Hd, Dk = cfg.n_kv_head, cfg.head_dim, cfg.n_kda_head, cfg.kda_head_dim
        self.K = torch.zeros(len(gp), B, Hk, max_len, D, device=dev, dtype=act)
        self.V = torch.zeros(len(gp), B, Hk, max_len, D, device=dev, dtype=act)
        self.S = torch.zeros(len(kp), B, Hd, Dk, Dk, device=dev)
        self.hist = torch.zeros(len(kp), B, cfg.kda_conv - 1, 3 * cfg.d_model, device=dev)
        self.pos = torch.zeros(B, dtype=torch.long, device=dev)     # tokens each row holds
        self.ao = cfg.always_on
        self.hmax = 0                                              # (host) above every row's position

    # ------------------------------------------------------------------ pieces
    def _bmm(self, a, b):
        return torch.bmm(a, b, out_dtype=torch.float32) if a.dtype == torch.bfloat16 else torch.bmm(a, b)

    def _mix(self, normed, raw, query, eps):
        """Depth mix over sources (normed: their unit-rms fp32 copies, raw: as they are) -> fp32 [N, d]."""
        q = query.float()
        logits = torch.stack([n @ q for n in normed], 0)
        alpha = torch.softmax(logits, 0)
        src = normed if self.cfg.attnres_norm else raw
        h = alpha[0][:, None] * src[0].float()
        for a, v in zip(alpha[1:], src[1:]):
            h = h + a[:, None] * v.float()
        return h

    def _moe(self, l, u):
        cfg, w = self.cfg, self.w
        N, d, h, E, k, ao = u.shape[0], cfg.d_model, cfg.d_expert, cfg.n_expert, cfg.top_k, self.ao
        idx, gates, _ = route(u, self.m["router"][l], self.bias[l], k, cfg.gate_norm)
        out = torch.zeros(N, d, device=u.device, dtype=torch.float32)
        for a in range(ao):                                        # always-on experts: every token
            e = a                                                  # (the always-on experts are the first ones)
            hid = u @ w["w_gu"][l][e]
            act = F.silu(hid[:, 0::2]) * hid[:, 1::2]
            act = (act.float() * gates[:, a:a + 1]).to(self.act)
            out += (act @ w["w_d"][l][e].t()).float()
        ri, rg = idx[:, ao:].reshape(-1), gates[:, ao:].reshape(-1)
        kk = k - ao
        order = torch.argsort(ri, stable=True)
        es = ri[order]
        counts = torch.bincount(ri, minlength=E)
        offs = torch.cumsum(counts, 0) - counts
        slot = torch.arange(es.numel(), device=u.device) - offs[es]
        cap = int(counts.max())
        tok = order // kk
        X = torch.zeros(E, cap, d, device=u.device, dtype=self.act)
        X[es, slot] = u[tok]
        H = torch.bmm(X, w["w_gu"][l])                             # [E, cap, 2h]
        A = F.silu(H[..., 0::2]) * H[..., 1::2]
        G = torch.zeros(E, cap, device=u.device)
        G[es, slot] = rg[order]
        A = (A.float() * G[..., None]).to(self.act)
        Y = torch.bmm(A, w["w_d"][l].transpose(1, 2))              # [E, cap, d]
        out.index_add_(0, tok, Y[es, slot].float())
        return out.to(self.act)

    def _attn(self, l, v, u, r0, r1, P, Lc):
        cfg, w, m = self.cfg, self.w, self.m
        R, t = P.shape
        N, d, H, Hk, D, eps = R * t, cfg.d_model, cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.norm_eps
        i, c = self.gi[l], self.gvi[v]
        q, k, vv = (u @ w["w_qkv"][i].t()).split((d, cfg.kv_dim, cfg.kv_dim), -1)
        q, k, vv = q.view(R, t, H, D), k.view(R, t, Hk, D), vv.view(R, t, Hk, D)
        cos, sin = self.cos[P][:, :, None, :], self.sin[P][:, :, None, :]
        rot = lambda x: torch.cat([x[..., :D // 2].float() * cos - x[..., D // 2:].float() * sin,
                                   x[..., :D // 2].float() * sin + x[..., D // 2:].float() * cos], -1)
        q = rms_norm(rot(q), m["qk_scale"][i][:, None], eps).to(self.act)
        k = rms_norm(rot(k), torch.ones((), device=u.device), eps).to(self.act)
        if cfg.attn_gate:
            vv = (vv.float() * torch.sigmoid((u @ w["w_vg"][i].t()).float()).view(R, t, Hk, 1)).to(self.act)
        rows = torch.arange(r0, r1, device=u.device)[:, None]
        self.K[c][rows, :, P] = k                                  # [R, t, Hk, D] into [rows, Hk, positions, D]
        self.V[c][rows, :, P] = vv
        Kc, Vc = self.K[c, r0:r1, :, :Lc], self.V[c, r0:r1, :, :Lc]          # [R, Hk, Lc, D]
        ratio = cfg.kv_ratio
        qh = q.view(R, t, Hk, ratio, D).permute(0, 2, 3, 1, 4).reshape(R * Hk, ratio * t, D)
        att = self._bmm(qh, Kc.reshape(R * Hk, Lc, D).transpose(1, 2)) / math.sqrt(D)     # [R*Hk, ratio*t, Lc] fp32
        att = att.view(R, Hk, ratio, t, Lc)
        keep = torch.arange(Lc, device=u.device)[None, None, None, None, :] <= P[:, None, None, :, None]
        att = torch.softmax(att.masked_fill(~keep, -float("inf")), -1).to(self.act)
        o = self._bmm(att.view(R * Hk, ratio * t, Lc), Vc.reshape(R * Hk, Lc, D))          # [R*Hk, ratio*t, D]
        o = o.view(R, Hk, ratio, t, D).permute(0, 3, 1, 2, 4).reshape(R, t, H, D)
        if cfg.attn_qgate:
            o = o * torch.sigmoid((u @ w["w_qg"][i].t()).float()).view(R, t, H, 1)
        return o.to(self.act).reshape(N, d) @ w["w_o"][l].t()

    def _kda(self, l, v, u, r0, r1, P, valid):
        cfg, w, m = self.cfg, self.w, self.m
        R, t = P.shape
        d, Dk, Hd = cfg.d_model, cfg.kda_head_dim, cfg.n_kda_head
        i, c = self.ki[l], self.kvi[v]
        pq, pk, pv, f1, g1, wb = (u @ w["kda_w"][i].t()).split((d, d, d, Dk, Dk, Hd), -1)
        hist = self.hist[c, r0:r1]
        q, k, vv, g, beta = kda_inputs(cfg, (pq, pk, pv, f1 @ w["kda_f2"][i].t(), wb), m["kda_conv"][i], m["kda_alog"][i],
                                       m["kda_dt"][i], self.act, (R, t), hist=hist)
        full = torch.cat([hist, torch.cat([pq, pk, pv], -1).float().view(R, t, 3 * d)], 1)       # [R, taps-1+t, 3d]
        n_real = valid.sum(1).long() if valid is not None else torch.full((R,), t, device=u.device)
        at = n_real[:, None] + torch.arange(cfg.kda_conv - 1, device=u.device)[None, :]
        self.hist[c, r0:r1] = full[torch.arange(R, device=u.device)[:, None], at]
        if valid is not None:                                      # padding: decay 1, no write: the state stays
            g = g * valid[:, :, None, None]
            beta = beta * valid[:, :, None]
        S = self.S[c, r0:r1]
        outs = []
        for j in range(t):
            S = S * g[:, j].exp()[..., None]
            kj = k[:, j]
            r = vv[:, j] - torch.einsum("bhd,bhde->bhe", kj, S)
            S = S + (beta[:, j][..., None] * kj)[..., None] * r[..., None, :]
            outs.append(torch.einsum("bhd,bhde->bhe", q[:, j], S))
        self.S[c, r0:r1] = S
        o = torch.stack(outs, 1)
        y = kda_output(cfg, o, g1 @ w["kda_g2"][i].t(), m["kda_gb"][i], m["kda_on"][i]).to(self.act)
        return y @ w["w_o"][l].t()

    @torch.no_grad()
    def forward(self, tokens, r0, r1, P, Lc, valid=None, last=None):
        """tokens [R, t] of rows r0:r1 at positions P [R, t] (all below Lc) -> logits [R, V] (fp32) at column last [R]
        (default t-1)."""
        cfg, m, w = self.cfg, self.m, self.w
        R, t = tokens.shape
        eps = cfg.norm_eps
        x0 = token_embedding(w["wte"], tokens, cfg)
        one = torch.ones((), device=x0.device)
        raw, normed, partial = [x0], [rms_norm(x0, one, eps)], None
        for sub in range(2 * cfg.n_virtual):
            v, is_moe = sub // 2, sub % 2 == 1
            l = self.sched[v]
            g = m["gains"][v, 2:] if is_moe else m["gains"][v, :2]
            if partial is None:
                h = self._mix(normed, raw, g[QUERY], eps)
            else:
                h = self._mix(normed + [rms_norm(partial, one, eps)], raw + [partial], g[QUERY], eps)
            u = rms_norm(h, g[PRE], eps).to(self.act)
            if is_moe:
                out = self._moe(l, u)
            elif cfg.is_kda(l):
                out = self._kda(l, v, u, r0, r1, P, valid)
            else:
                out = self._attn(l, v, u, r0, r1, P, Lc)
            partial = out if partial is None else partial + out
            if (sub + 1) % cfg.block_sublayers == 0:
                raw.append(partial)
                normed.append(rms_norm(partial, one, eps))
                partial = None
        last = torch.full((R,), t - 1, device=tokens.device) if last is None else last
        sel = torch.arange(R, device=tokens.device) * t + last
        fin = m["final"]
        h = self._mix([n[sel] for n in normed], [r[sel] for r in raw], fin[QUERY], eps)
        x = rms_norm(h, fin[PRE], eps).to(self.act)
        return (x @ w["lm_head"].t()).float()

    # ------------------------------------------------------------------ use
    @torch.no_grad()
    def prefill(self, prompts, chunk=32, pad=0):
        """prompts: lists of token ids, one per row (len == B). Returns the logits after each prompt [B, V]."""
        out = []
        for r0 in range(0, len(prompts), chunk):
            ps = prompts[r0:r0 + chunk]
            R, t = len(ps), max(len(p) for p in ps)
            x = torch.full((R, t), pad, dtype=torch.long)
            valid = torch.zeros(R, t, dtype=torch.bool)
            for j, p in enumerate(ps):
                x[j, :len(p)] = torch.tensor(p)
                valid[j, :len(p)] = True
            x, valid = x.to(self.dev), valid.to(self.dev)
            P = torch.arange(t, device=self.dev)[None, :].expand(R, t)
            lens = valid.sum(1)
            out.append(self.forward(x, r0, r0 + R, P, t, valid.float(), last=lens - 1))
            self.pos[r0:r0 + R] = lens
            self.hmax = max(self.hmax, t)
        return torch.cat(out)

    @torch.no_grad()
    def step(self, tokens):
        """tokens [B] (one per row) -> logits [B, V]."""
        P = self.pos[:, None]
        logits = self.forward(tokens[:, None], 0, self.B, P, self.hmax + 1)
        self.pos += 1
        self.hmax += 1
        return logits

    def compact(self, keep):
        """Keep only the rows keep (index tensor), in that order."""
        self.K, self.V = self.K[:, keep].contiguous(), self.V[:, keep].contiguous()
        self.S, self.hist = self.S[:, keep].contiguous(), self.hist[:, keep].contiguous()
        self.pos = self.pos[keep]
        self.B = len(keep)
