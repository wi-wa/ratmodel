"""Text completions from the current weights (scripts/train.py --sample_n): what the model writes after a prompt.

Plain PyTorch in fp32 on the master weights, the same maths as src/ref_model.py, with what every layer needs of the
earlier tokens kept (a grouped-query attention layer: their keys and values; a KDA layer: its state and the last
projections its convolution reads): a prompt is run once, then one position per new token. scripts/check_sample.py compares the logits
with the reference. Every prompt gets two completions: a greedy one (always the most likely token) and a sampled
one, drawn at TEMPERATURE with random numbers that are the same at every point of every run, so that two
completions differ only because the weights do.
"""
import base64
import math
import torch
import torch.nn.functional as F

from .ref_model import rope_tables, apply_rope, rms_norm, qk_norm, depth_mix, route, kda_inputs, kda_output, kda_scan, token_embedding, PRE, QUERY

NEW_TOKENS = 256       # length of a completion (128 until 26 Nov 2026)
TEMPERATURE = 0.8      # of the sampled completion
MAX_PROMPT = 1024      # a longer prompt keeps its last MAX_PROMPT tokens
CHUNK = 16             # tokens per gather of expert weights (16 tokens: 0.5 GB at the main widths)


class Tokenizer:
    """The corpus tokenizer (a tiktoken encoding: split pattern, byte-pair ranks, one end-of-text id). A corpus whose
    documents start with <bos> and may hold control tokens (scripts/mix2_build.py) names them in "special" and "bos"."""

    def __init__(self, spec):
        import re, tiktoken
        self.bytes = [base64.b64decode(t) for t in spec["tokens"]]
        self.eos = spec["eos"]
        self.bos = spec.get("bos")
        self.special = dict(spec.get("special") or {})
        self.names = {i: n for n, i in self.special.items()}
        self.cut = re.compile("(" + "|".join(re.escape(n) for n in sorted(self.special, key=len, reverse=True)) + ")") if self.special else None
        self.enc = tiktoken.Encoding(name="corpus", pat_str=spec["pattern"],
                                     mergeable_ranks={b: r for r, b in enumerate(self.bytes)},
                                     special_tokens={**self.special, "<|endoftext|>": self.eos},
                                     explicit_n_vocab=len(self.bytes) + len(self.special) + 1)

    def encode(self, text):
        """A prompt as the corpus would hold it: <bos> first where the corpus has one, then the text. A control token
        written out in a prompt ("<user>What is 2 + 2?<end_of_turn>\n<assistant>") becomes that token, so a
        visualization sample can be a conversation in mwdf's chat template."""
        ids = [] if self.bos is None else [self.bos]
        for piece in (self.cut.split(text) if self.cut else [text]):
            if piece in self.special:
                if not (piece == "<bos>" and ids == [self.bos]):     # (a prompt that writes its own <bos>)
                    ids.append(self.special[piece])
            elif piece:
                ids += self.enc.encode_ordinary(piece)
        return ids

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            out += self.bytes[i] if i < len(self.bytes) else self.names.get(i, "").encode()
        return bytes(out).decode("utf-8", errors="replace")


class Decoder:
    """Forward pass in pieces for B rows of equal length: step() takes the next positions of every row."""

    def __init__(self, model, cfg, B, max_len):
        self.model, self.bias, self.cfg, self.n = model, model.bias, cfg, 0
        dev = model.master["wte"].device
        self.cos, self.sin = rope_tables(cfg, max_len, dev)
        self.gi = {l: i for i, l in enumerate(cfg.gqa_layers)}     # a layer's place among the layers of its kind (weights)
        self.ki = {l: i for i, l in enumerate(cfg.kda_layers)}
        self.sched = cfg.schedule                                  # the layer of every layer pass; the keys, values and
        gp = [v for v, l in enumerate(self.sched) if not cfg.is_kda(l)]      # states below are per pass (a looped layer
        kp = [v for v, l in enumerate(self.sched) if cfg.is_kda(l)]          # has one per pass)
        self.gvi, self.kvi = {v: i for i, v in enumerate(gp)}, {v: i for i, v in enumerate(kp)}
        shape = (len(gp), B, cfg.n_kv_head, max_len, cfg.head_dim)
        self.K, self.V = torch.empty(shape, device=dev), torch.empty(shape, device=dev)   # per GQA pass; K after RoPE and QK-norm
        Hd, D = cfg.n_kda_head, cfg.kda_head_dim                   # per KDA pass: the state of every head, and the
        self.S = torch.zeros(len(kp), B, Hd, D, D, device=dev)                            # q, k, v projections of the
        self.hist = torch.zeros(len(kp), B, cfg.kda_conv - 1, 3 * cfg.d_model, device=dev)   # last tokens

    def repeat_rows(self, n):
        """Every row n times: the completions of one prompt continue from the same state."""
        self.K, self.V = self.K.repeat(1, n, 1, 1, 1), self.V.repeat(1, n, 1, 1, 1)
        self.S, self.hist = self.S.repeat(1, n, 1, 1, 1), self.hist.repeat(1, n, 1, 1)

    @torch.no_grad()
    def step(self, tokens, last_only=True):
        """tokens [B, t] -> logits for the last new position [B, V], or for all of them [B, t, V]."""
        cfg, mo = self.cfg, self.model     # (expert sharding, src/parallel.py: the experts from the bf16 working copies)
        m = {**mo.master, **{k: mo.work[k] for k in getattr(mo, "sharded_keys", ())}}
        B, t = tokens.shape
        N, d, H, Hk, D, eps = B * t, cfg.d_model, cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.norm_eps
        p0, p1 = self.n, self.n + t
        cos, sin = self.cos[p0:p1], self.sin[p0:p1]
        pos = torch.arange(p1, device=tokens.device)
        causal = pos[None, :] <= pos[p0:, None]                                        # [t, p1]
        b, partial = [token_embedding(m["wte"], tokens, cfg)], None
        for sub in range(2 * cfg.n_virtual):
            v, is_moe = sub // 2, sub % 2 == 1
            l = self.sched[v]
            g = m["gains"][v, 2:] if is_moe else m["gains"][v, :2]
            h, _ = depth_mix(b + ([partial] if partial is not None else []), g[QUERY], eps, cfg.attnres_norm)
            u = rms_norm(h, g[PRE], eps)
            if not is_moe and cfg.is_kda(l):
                i, c = self.ki[l], self.kvi[v]
                pq, pk, pv, f1, g1, wb = (u @ m["kda_w"][i].t()).split((d, d, d, cfg.kda_head_dim, cfg.kda_head_dim, cfg.n_kda_head), -1)
                q, k, vv, dec, beta = kda_inputs(cfg, (pq, pk, pv, f1 @ m["kda_f2"][i].t(), wb), m["kda_conv"][i], m["kda_alog"][i],
                                                 m["kda_dt"][i], torch.float32, (B, t), hist=self.hist[c])
                self.hist[c] = torch.cat([self.hist[c], torch.cat([pq, pk, pv], -1).view(B, t, 3 * d)], 1)[:, -(cfg.kda_conv - 1):]
                o, self.S[c] = kda_scan(q, k, vv, dec, beta, self.S[c])
                out = kda_output(cfg, o, g1 @ m["kda_g2"][i].t(), m["kda_gb"][i], m["kda_on"][i]) @ m["w_o"][l].t()
            elif not is_moe:
                i, c = self.gi[l], self.gvi[v]
                q, k, vv = (u @ m["w_qkv"][i].t()).split((d, cfg.kv_dim, cfg.kv_dim), -1)
                q, k, vv = q.view(B, t, H, D), k.view(B, t, Hk, D), vv.view(B, t, Hk, D)
                q, k = qk_norm(apply_rope(q, cos, sin), apply_rope(k, cos, sin), m["qk_scale"][i], eps)
                if cfg.attn_gate:
                    vv = vv * torch.sigmoid(u @ m["w_vg"][i].t()).view(B, t, Hk, 1)
                self.K[c, :, :, p0:p1], self.V[c, :, :, p0:p1] = k.transpose(1, 2), vv.transpose(1, 2)
                kx, vx = (z[c, :, :, :p1].repeat_interleave(cfg.kv_ratio, 1) for z in (self.K, self.V))    # head h reads h // kv_ratio
                att = q.transpose(1, 2) @ kx.transpose(-1, -2) / math.sqrt(D)                           # [B, H, t, p1]
                o = torch.softmax(att.masked_fill(~causal, -float("inf")), -1) @ vx
                if cfg.attn_qgate:
                    o = o * torch.sigmoid(u @ m["w_qg"][i].t()).view(B, t, H).transpose(1, 2)[..., None]
                out = o.transpose(1, 2).reshape(N, d) @ m["w_o"][l].t()
            else:
                idx, gates, _ = route(u, m["router"][l], self.bias[l], cfg.top_k, cfg.gate_norm)
                out = torch.empty(N, d, device=u.device)
                for a in range(0, N, CHUNK):
                    ii = idx[a:a + CHUNK]                                                # [n, k]
                    hid = torch.einsum("nd,nkdh->nkh", u[a:a + CHUNK], m["w_gu"][l][ii].float())  # gate: even columns, up: odd
                    act = F.silu(hid[..., 0::2]) * hid[..., 1::2]
                    act = act * gates[a:a + CHUNK, :, None]
                    out[a:a + CHUNK] = torch.einsum("nkh,nkdh->nd", act, m["w_d"][l][ii].float())
            partial = out if partial is None else partial + out
            if (sub + 1) % cfg.block_sublayers == 0:
                b.append(partial)
                partial = None
        fin = m["final"]
        h, _ = depth_mix(b, fin[QUERY], eps, cfg.attnres_norm)
        x = rms_norm(h, fin[PRE], eps).view(B, t, d)
        self.n = p1
        return x[:, -1] @ m["lm_head"].t() if last_only else x @ m["lm_head"].t()


def gumbel(seed, n, vocab):
    """Fixed random numbers for the sampled completion: argmax(logits / T + gumbel) is a draw from softmax(logits / T)."""
    u = torch.rand(n, vocab, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return (-torch.log(-torch.log(u.clamp(1e-300, 1 - 1e-16)))).float()


@torch.no_grad()
def complete(model, cfg, prompt_ids, eos, noise, n_new=NEW_TOKENS, stop=(), greedy=True):
    """Token ids of the greedy and of the sampled completion of one prompt. A completion ends at end-of-text (not
    kept) or at a token of `stop` (kept: an SFT run's <end_of_turn>, as scripts/sft.py). greedy=False: the sampled
    completion only (the greedy one is [])."""
    dev = model.master["wte"].device
    ids = torch.tensor(prompt_ids[-min(MAX_PROMPT, cfg.ctx - n_new):], device=dev)
    nr = 2 if greedy else 1
    dec = Decoder(model, cfg, 1, len(ids) + n_new)
    logits = dec.step(ids[None, :]).expand(nr, -1)             # the prompt once; then row 0 greedy, row 1 sampled
    if nr > 1:
        dec.repeat_rows(nr)
    out, live = [[] for _ in range(nr)], [True] * nr
    for i in range(n_new):
        nxt = torch.stack(([logits[0].argmax()] if greedy else []) + [(logits[-1] / TEMPERATURE + noise[i]).argmax()])
        for r, tok in enumerate(nxt.tolist()):
            if live[r] and tok != eos:
                out[r].append(tok)
            live[r] = live[r] and tok != eos and tok not in stop
        if not any(live) or i == n_new - 1:
            break
        logits = dec.step(nxt[:, None])
    return (out[0], out[1]) if greedy else ([], out[0])


class Sampler:
    """The prompts of a run (numbered from 1; empty ones are left out) and their completions at the current weights."""

    def __init__(self, spec, prompts, cfg, sft=False):
        """sft: as scripts/sft.py's samples (the SFT page compares them): the prompts of src/sft_prompts.py numbered
        from 0 (their random numbers 1000 + i as there), sampled only, a completion ends at <end_of_turn> too."""
        self.tok, self.sft = Tokenizer(spec), sft
        keep = [(i + (0 if sft else 1), p) for i, p in enumerate(prompts) if p and self.tok.encode(p)]
        self.numbers, self.prompts = [i for i, _ in keep], [p for _, p in keep]
        self.ids = [self.tok.encode(p) for p in self.prompts]
        self.noise = [gumbel(1000 + i, NEW_TOKENS, cfg.vocab) for i in self.numbers]
        self.stop = (self.tok.special["<end_of_turn>"],) if sft else ()

    def run(self, model, cfg):
        dev = model.master["wte"].device
        out = []
        for ids, noise in zip(self.ids, self.noise):
            greedy, sampled = complete(model, cfg, ids, self.tok.eos, noise.to(dev), stop=self.stop, greedy=not self.sft)
            out.append(dict(sampled=self.tok.decode(sampled)) if self.sft else
                       dict(greedy=self.tok.decode(greedy), sampled=self.tok.decode(sampled)))
        return out
