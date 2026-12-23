"""Sampler for RL rollouts, second version: the decode step as fused kernels (rl/fused.cu) replayed as one CUDA graph,
and continuous batching (a slot whose rollout ended takes the next rollout from the queue at once).

  s = Sampler2(master, bias, cfg)
  tokens, logprobs, stats = s.generate(prompts, n, max_new, stop, slots=256)

Per step and sublayer: a depth-mix kernel, the sublayer, a kernel that adds its output to the block's partial sum.
KDA: projections (cuBLAS), one kernel for convolution to output gate with the recurrence in it, out projection.
Attention: projections, one kernel (RoPE, QK-norm, gates, softmax over the row's own length), out projection.
Experts: router scores, top-k, a plan that puts every expert's (token, expert) pairs into tiles of R rows, two batched
products that read each tile's expert matrices through pointers (no copy of weights, any imbalance of the experts
fits), SwiGLU, sum per token. The batched products compute the first Tb tiles (Tb follows the number in use, far
below the worst case T); tiles past Tb, if any are in use, go through two plain kernels.
Prompts are prefilled once by FastDecoder's forward; a slot starts from a copy of its prompt's state.
The maths is src/fast_decode.py's except: attention weights are not rounded to bf16 before they multiply the values.
"""
import math, os, time
import torch

from src.ref_model import rope_tables, PRE, QUERY
from src.fast_decode import FastDecoder
from . import fused as F_
from .sampler import load_weights          # noqa: F401  (for the scripts)


class Sampler2(FastDecoder):
    def __init__(self, master, bias, cfg, graph=True, adapt=True):
        super().__init__(master, bias, cfg, 0, 1, act=torch.bfloat16)
        assert cfg.kda_head_dim == 128 and cfg.head_dim == 128 and cfg.kda_conv == 4 and cfg.kv_ratio == 4
        assert cfg.n_expert == 256 and not cfg.attnres_norm and cfg.d_model <= 1024 and cfg.d_model % 32 == 0
        assert cfg.n_kda_head * cfg.kda_head_dim == cfg.d_model
        F_.lib()
        w, m = self.w, self.m
        tc = lambda x: x.transpose(-1, -2).contiguous()
        self.wo_t = tc(w["w_o"])                                             # [L, d, d]    out = y @ wo_t[l]
        self.kda_t, self.f2_t, self.g2_t = tc(w["kda_w"]), tc(w["kda_f2"]), tc(w["kda_g2"])
        self.attn_t = tc(torch.cat([w["w_qkv"], w["w_vg"], w["w_qg"]], 1))    # [G, d, d + 2 kvd + Hk + H]
        self.router_t = tc(m["router"].float())                              # [L, d, E]
        self.wd_t = tc(w["w_d"])                                             # [L, E, h, d]
        self.head_t = tc(w["lm_head"])
        self.bias32 = self.bias.float().contiguous()
        self.use_graph, self.adapt = graph, adapt
        self.temp, self.seed = 1.0, 0
        self.counter = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.graph, self.B = None, 0

    def refresh(self):
        """After the weights in self.w changed in place (a merged adapter): the transposed copies the step reads."""
        w = self.w
        tc = lambda x: x.transpose(-1, -2)
        self.wo_t.copy_(tc(w["w_o"]))
        self.kda_t.copy_(tc(w["kda_w"]))
        self.attn_t.copy_(tc(torch.cat([w["w_qkv"], w["w_vg"], w["w_qg"]], 1)))

    # ------------------------------------------------------------------ state
    def prefill_prompts(self, prompts, max_new):
        """The prompts' states after their last token (FastDecoder's forward), kept to start slots from."""
        cfg, dev = self.cfg, self.dev
        P, T = len(prompts), max(map(len, prompts))
        self.Lmax = T + max_new + 1
        self.cos, self.sin = rope_tables(cfg, self.Lmax, dev)
        G, Kd = len(self.gvi), len(self.kvi)
        Hk, D, Hd = cfg.n_kv_head, cfg.head_dim, cfg.n_kda_head
        self.B, self.max_len = P, T
        self.K = torch.zeros(G, P, Hk, T, D, device=dev, dtype=self.act)
        self.V = torch.zeros(G, P, Hk, T, D, device=dev, dtype=self.act)
        self.S = torch.zeros(Kd, P, Hd, D, D, device=dev)
        self.hist = torch.zeros(Kd, P, cfg.kda_conv - 1, 3 * cfg.d_model, device=dev)
        self.pos = torch.zeros(P, dtype=torch.long, device=dev)
        self.hmax = 0
        lg = self.prefill(prompts)
        self.snap = dict(K=self.K, V=self.V, S=self.S, hist=self.hist, pos=self.pos.int(), logits=lg, T=T)

    def alloc(self, B):
        """B slots (empty) and the step's buffers."""
        cfg, dev = self.cfg, self.dev
        G, Kd = len(self.gvi), len(self.kvi)
        Hk, D, Hd, d, E, k, h = cfg.n_kv_head, cfg.head_dim, cfg.n_kda_head, cfg.d_model, cfg.n_expert, cfg.top_k, cfg.d_expert
        bf = dict(device=dev, dtype=torch.bfloat16)
        self.B = B
        self.K = torch.zeros(G, B, Hk, self.Lmax, D, **bf)
        self.V = torch.zeros(G, B, Hk, self.Lmax, D, **bf)
        self.S = torch.zeros(Kd, B, Hd, D, D, device=dev)
        self.hist = torch.zeros(Kd, B, 3, 3 * d, device=dev)
        self.pos32 = torch.zeros(B, dtype=torch.int32, device=dev)
        self._buffers()

    def _buffers(self):
        cfg, dev, B = self.cfg, self.dev, self.B
        d, E, k, h = cfg.d_model, cfg.n_expert, cfg.top_k, cfg.d_expert
        bf = dict(device=dev, dtype=torch.bfloat16)
        nsrc = 2 * cfg.n_virtual // cfg.block_sublayers + 2
        self.Nrm, self.Raw = torch.zeros(nsrc, B, d, device=dev), torch.zeros(nsrc, B, d, device=dev)
        self.u, self.u32, self.partial = torch.zeros(B, d, **bf), torch.zeros(B, d, device=dev), torch.zeros(B, d, **bf)
        self.ybuf, self.mout = torch.zeros(B, d, **bf), torch.zeros(B, d, **bf)
        self.tok = torch.zeros(B, dtype=torch.long, device=dev)
        self.lp = torch.zeros(B, device=dev)
        self.ent = torch.zeros(B, device=dev)
        self.live = torch.ones(B, dtype=torch.int32, device=dev)    # 0: the slot's rollout ended and nothing took its place; it stays where it is
        P = B * k
        R = self.R = int(os.environ.get("RL_R", 0)) or max(4, min(32, B // 8))
        T = self.T = P // R + min(E, P)                             # tiles: sum over experts of ceil(pairs / R) is at most this
        self.idx, self.gate = torch.zeros(P, dtype=torch.int32, device=dev), torch.zeros(P, device=dev)
        self.idxrec = torch.zeros(B, cfg.n_virtual, k, dtype=torch.uint8, device=dev)   # (generate(routes=True)) the step's experts per slot and expert pass
        self.posOf = torch.zeros(P, dtype=torch.int32, device=dev)
        self.X, self.Hh = torch.zeros(T * R, d, **bf), torch.zeros(T * R, 2 * h, **bf)
        self.A, self.Y, self.Gt = torch.zeros(T * R, h, **bf), torch.zeros(T * R, d, **bf), torch.zeros(T * R, device=dev)
        ar = torch.arange(T, device=dev)
        self.pAup, self.pAdn = torch.zeros(T, dtype=torch.int64, device=dev), torch.zeros(T, dtype=torch.int64, device=dev)
        self.pX, self.pH = self.X.data_ptr() + ar * (R * d * 2), self.Hh.data_ptr() + ar * (R * 2 * h * 2)
        self.pA, self.pY = self.A.data_ptr() + ar * (R * h * 2), self.Y.data_ptr() + ar * (R * d * 2)
        self.used = torch.zeros(cfg.n_virtual, 2, dtype=torch.int32, device=dev)   # per expert pass: tiles, experts in use
        self.peak = torch.zeros(cfg.n_virtual, dtype=torch.int32, device=dev)   # per pass: most tiles in use since the last look
        self.Tb, self.nstep = [T] * cfg.n_virtual, 0                                  # tiles the batched products compute (the rest: uptile/dntile)
        self.graph = None

    def set_slots(self, slots, prompts):
        """Slots (index tensor) start from the states of the prompts (index tensor)."""
        sn = self.snap
        T = sn["T"]
        self.K[:, slots, :, :T] = sn["K"][:, prompts]
        self.V[:, slots, :, :T] = sn["V"][:, prompts]
        self.S[:, slots] = sn["S"][:, prompts]
        self.hist[:, slots] = sn["hist"][:, prompts]
        self.pos32[slots] = sn["pos"][prompts]

    def compact(self, keep):
        """Keep these slots (ascending), as the first len(keep): in place, a layer pass at a time, so nothing near the size
        of the keys and values is allocated; the state's memory stays as large as it was."""
        n = len(keep)
        L = int(self.pos32[keep].max()) + 1
        for g in range(self.K.shape[0]):
            self.K[g, :n, :, :L] = self.K[g, keep, :, :L]
            self.V[g, :n, :, :L] = self.V[g, keep, :, :L]
        for g in range(self.S.shape[0]):
            self.S[g, :n] = self.S[g, keep]
            self.hist[g, :n] = self.hist[g, keep]
        self.pos32 = self.pos32[keep].contiguous()
        self.B = n
        self._buffers()

    # ------------------------------------------------------------------ the step
    def _step(self):
        """One token further for every slot: reads self.tok [B]; leaves the logits in self.lg [B, V] (bf16), the next token
        sampled from them in self.tok and its log-probability in self.lp."""
        cfg, m, B = self.cfg, self.m, self.B
        d, eps, E, k, h = cfg.d_model, cfg.norm_eps, cfg.n_expert, cfg.top_k, cfg.d_expert
        Hd, Hk, D = cfg.n_kda_head, cfg.n_kv_head, cfg.head_dim
        c, p = F_.call, lambda t: t.data_ptr()
        Nrm, Raw, u = self.Nrm, self.Raw, self.u
        c("f_emb", p(self.w["wte"]), p(self.tok), p(Raw[0]), p(Nrm[0]), eps, B, d)
        s, first = 1, True
        for sub in range(2 * cfg.n_virtual):
            v, is_moe = sub // 2, sub % 2 == 1
            l = self.sched[v]
            g = m["gains"][v, 2:] if is_moe else m["gains"][v, :2]
            c("f_mix", p(Nrm), p(Raw), s if first else s + 1, p(g[QUERY]), p(g[PRE]), eps, p(u), p(self.u32) if is_moe else None, B, d)
            if is_moe:
                sc = self.u32 @ self.router_t[l]
                c("f_route", p(sc), p(self.bias32[l]), p(self.idx), p(self.gate), B, E, k, int(cfg.gate_norm))
                if getattr(self, "rec", False):
                    self.idxrec[:, v].copy_(self.idx.view(B, k))
                wgu, wd = self.w["w_gu"][l], self.wd_t[l]
                c("f_plan", p(self.idx), B * k, E, self.R, self.T, p(self.posOf), p(self.pAup), p(self.pAdn),
                  wgu.data_ptr(), d * 2 * h * 2, wd.data_ptr(), h * d * 2, p(self.used[v]), p(self.peak[v:]))
                c("f_gather", p(u), p(self.posOf), p(self.gate), p(self.X), p(self.Gt), B * k, k, d)
                R, T, Tb, tr = self.R, self.T, self.Tb[v], int(self.R >= 8)
                F_.gemm_batched(2 * h, R, d, self.pAup, 2 * h, self.pX, d, self.pH, 2 * h, Tb)
                if Tb < T:
                    c("f_uptile", p(self.pAup), p(self.X), p(self.Hh), p(self.used[v]), Tb, T - Tb, R, d, 2 * h)
                c("f_swiglu", p(self.Hh), p(self.Gt), p(self.A), T * R, h)
                if tr:                                             # Y^T = A^T W: faster for tiles of many rows
                    F_.gemm_batched(R, d, h, self.pA, h, self.pAdn, d, self.pY, R, Tb, 1, 1)
                else:
                    F_.gemm_batched(d, R, h, self.pAdn, d, self.pA, h, self.pY, d, Tb)
                if Tb < T:
                    c("f_dntile", p(self.pAdn), p(self.A), p(self.Y), p(self.used[v]), Tb, T - Tb, R, d, h, tr)
                c("f_moeout", p(self.Y), p(self.posOf), p(self.mout), B, k, d, R, tr)
                out = self.mout
            elif cfg.is_kda(l):
                i, ci = self.ki[l], self.kvi[v]
                proj = u @ self.kda_t[i]
                f = proj[:, 3 * d:3 * d + D].contiguous() @ self.f2_t[i]
                gl = proj[:, 3 * d + D:3 * d + 2 * D].contiguous() @ self.g2_t[i]
                c("f_kda", p(self.S[ci]), p(proj), p(f), p(gl), p(self.hist[ci]), p(m["kda_conv"][i]), p(m["kda_alog"][i]),
                  p(m["kda_dt"][i]), p(m["kda_gb"][i]), p(m["kda_on"][i]), p(self.ybuf), p(self.live), B, Hd, d, proj.shape[1], cfg.kda_floor, eps)
                out = self.ybuf @ self.wo_t[l]
            else:
                i, ci = self.gi[l], self.gvi[v]
                proj = u @ self.attn_t[i]
                c("f_attn", p(proj), p(self.K[ci]), p(self.V[ci]), p(self.pos32), p(self.cos), p(self.sin), p(m["qk_scale"][i]),
                  p(self.ybuf), B, Hk, self.Lmax, proj.shape[1], d, cfg.kv_dim, eps)
                out = self.ybuf @ self.wo_t[l]
            c("f_acc", p(self.partial), p(out), int(first), p(Raw[s]), p(Nrm[s]), eps, B, d)
            first = False
            if (sub + 1) % cfg.block_sublayers == 0:
                s, first = s + 1, True
        fin = m["final"]
        c("f_mix", p(Nrm), p(Raw), s, p(fin[QUERY]), p(fin[PRE]), eps, p(u), None, B, d)
        self.lg = u @ self.head_t                                  # [B, V] bf16
        c("f_sample", p(self.lg), 1.0 / self.temp, self.seed, p(self.counter), p(self.tok), p(self.lp), p(self.ent), B, self.lg.shape[1])
        self.pos32 += self.live                                    # (a slot that ran on would pass the end of its keys and values)

    @torch.no_grad()
    def advance(self):
        """A step from the tokens in self.tok; afterwards self.tok and self.lp hold the sampled tokens and their log-probs."""
        self.nstep += 1
        if self.adapt and self.nstep % 32 == 0:                    # the batched products' budgets follow the tiles in use
            pk = self.peak.tolist()
            self.peak.zero_()
            new = [min(self.T, int(x * 1.15) + 4) for x in pk]
            if any(n > t or n < 0.8 * t for n, t in zip(new, self.Tb)):
                self.Tb, self.graph = [max(n, t) if n >= 0.8 * t else n for n, t in zip(new, self.Tb)], None
        if self.graph is None:
            self._step()                                           # this step as it is; the following ones replayed
            self.cur = self.lg
            if self.use_graph:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._step()
                self.graph = g
        else:
            self.graph.replay()
            self.cur = self.lg

    @torch.no_grad()
    def step(self, tokens):
        """tokens [B] -> logits [B, V] fp32 (for tests: teacher forcing)."""
        self.tok.copy_(tokens)
        self.advance()
        return self.cur.float()

    def start(self, prompts, n, max_new):
        """n slots per prompt (for tests): the logits after the prompts [len * n, V]."""
        self.prefill_prompts(prompts, max_new)
        self.alloc(len(prompts) * n)
        pr = torch.arange(len(prompts), device=self.dev).repeat_interleave(n)
        self.set_slots(torch.arange(self.B, device=self.dev), pr)
        return self.snap["logits"][pr]

    # ------------------------------------------------------------------ rollouts
    @torch.no_grad()
    def generate(self, prompts, n, max_new, stop, temp=1.0, seed=0, slots=None, shrink=0.75, progress=None, turn_end=None,
                 arrays=False, order=False, on_done=None, routes=False, think=None, budget=None):
        """n sampled trajectories per prompt, up to max_new tokens each or to a token of `stop` (kept as the last one).
        At most `slots` rollouts run at a time; a slot that ends takes the next rollout. Returns tokens and
        log-probabilities (a list per trajectory, trajectory j of prompt i at i * n + j) and stats; with arrays=True a
        dict of numpy arrays instead of the lists: tokens, logprob, entropy (of the distribution each token was sampled
        from), forced [rollouts, max_new], length, ended [rollouts].
        turn_end(rollout, tokens so far) is asked when a rollout samples a stop token: None ends the rollout, a list of
        tokens goes into the rollout's context next (a tool's result; flagged in `forced`, log-probability 0), after
        which it samples on; an object with ready() (-> None while the tool runs, then the list of tokens) makes the
        slot wait without holding the others up: its state is frozen (live = 0) until the tokens are there.
        on_done(rollout) is called when a rollout is over.
        think = (id of <think>, id of </think>) and budget [rollouts] (0: none): a rollout that has sampled budget
        tokens of reasoning in a turn (from the prompt's or a fed <think>) without closing it is fed </think> as its
        next token (flagged in `forced`); arrays then has think_forced [rollouts], how often that happened. The step samples on the GPU; which rollout sits in which slot is kept here, in numpy."""
        import numpy as np
        dev = self.dev
        self.rec = bool(routes)                                    # routes: also return the experts every token was computed with
        nv, kk = self.cfg.n_virtual, self.cfg.top_k                # (routes [rollouts, max_new, expert passes, top_k] uint8: those of the
        rng = np.random.default_rng(seed)                          # step that produced the token; route_ok: where they are known)
        self.temp, self.seed = temp, seed
        self.counter.zero_()
        t0 = time.perf_counter()
        self.prefill_prompts(prompts, max_new)
        N = len(prompts) * n
        B = min(slots or N, N)
        self.alloc(B)
        lp0 = torch.log_softmax(self.snap["logits"].double() / temp, -1)                   # [prompts, V]
        en0 = -(lp0.exp() * lp0).sum(-1).cpu().numpy()
        lp0 = lp0.cpu().numpy()
        cdf0 = np.cumsum(np.exp(lp0), -1)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        toks, lps = np.zeros((N, max_new), np.int32), np.zeros((N, max_new), np.float32)
        ents, forced = np.zeros((N, max_new), np.float32), np.zeros((N, max_new), bool)
        lens, ended = np.zeros(N, np.int64), np.zeros(N, bool)
        rts = np.zeros((N, max_new, nv, kk), np.uint8) if routes else None      # (zero pages are not touched: memory = tokens generated * 128 bytes)
        rok = np.zeros((N, max_new), bool) if routes else None
        held = {}                                                  # slot -> the experts of the step that took in its stop token, while it waits
        stop_a = np.array(sorted(stop))
        queue = {}                                                 # slot -> tokens it is still to be fed
        capped = think is not None and budget is not None and bool(np.any(np.asarray(budget) > 0))
        budget = np.asarray(budget, np.int64) if capped else None
        n_forced = np.zeros(N, np.int64)                           # (think budget: the </think> fed to a rollout)
        wait = {}                                                  # slot -> the pending tool result it waits for

        def first(pr):                                             # a first token for each of these prompts
            u = rng.random(len(pr))
            tk = np.array([min(int(np.searchsorted(cdf0[p], x * cdf0[p, -1], side="right")), cdf0.shape[1] - 1) for p, x in zip(pr, u)])
            return tk, lp0[pr, tk], en0[pr]

        # Which rollout starts next. order=False: in turn. order=True (measured 9 Dec: no faster, kept as an option): the
        # first slots go round the prompts; after that the prompt whose finished rollouts
        # were longest so far (none finished yet: before all others), so that the long rollouts start early and short
        # ones fill the end. The rollouts of a prompt are exchangeable, so the order changes nothing but the time.
        P = len(prompts)
        started, n_done, sum_len = np.zeros(P, np.int64), np.zeros(P, np.int64), np.zeros(P, np.float64)

        def take(k):
            out = np.zeros(k, np.int64)
            for i in range(k):
                if qn + i < min(B, N) or not order:
                    p = (qn + i) % P if order else (qn + i) // n
                    if started[p] >= n:
                        p = int(np.argmin(started))
                else:
                    score = np.where(n_done > 0, sum_len / np.maximum(n_done, 1), 1e9) - 1e-3 * started
                    score[started >= n] = -1e30
                    p = int(np.argmax(score))
                out[i] = p * n + started[p]
                started[p] += 1
            return out

        qn = 0
        rid = take(B)                                              # the rollout in each slot
        ln = np.zeros(B, np.int64)                                 # its tokens so far
        active = np.ones(B, bool)
        fr = np.zeros(B, bool)                                     # the slot's current token was fed, not sampled
        rc, inth = np.zeros(B, np.int64), np.ones(B, bool)         # reasoning tokens of the slot's turn so far; is it reasoning (a rollout starts so)
        parked = np.zeros(B, bool)                                 # the slot waits for a tool
        gated = np.zeros(B, bool)                                  # ... and its state is frozen on the GPU (live = 0)
        owed, park_steps = False, 0                                # a slot parked in this round still has its stop token to take in
        self.set_slots(torch.arange(B, device=dev), torch.as_tensor(rid // n, device=dev))
        tk, tl, te = first(rid // n)
        ti, tv = np.zeros((B, nv, kk), np.uint8), np.zeros(B, bool)   # the experts behind tk; tv: known (not for a rollout's first token: from the prefill)
        fresh = True                                               # tk has tokens the GPU does not have yet
        qn, steps, row_steps, n_compact = B, 0, 0, 0
        order = order and B < N
        while True:
            a = np.nonzero(active & ~parked)[0]
            while True:                                            # record; slots that ended take waiting rollouts
                r = rid[a]
                toks[r, ln[a]], lps[r, ln[a]], ents[r, ln[a]], forced[r, ln[a]] = tk[a], tl[a], te[a], fr[a]
                if routes:
                    rts[r, ln[a]], rok[r, ln[a]] = ti[a], tv[a]
                ln[a] += 1
                if capped:
                    opened, closed_ = tk[a] == think[0], tk[a] == think[1]
                    inth[a] = (inth[a] | opened) & ~closed_
                    rc[a] = np.where(opened, 0, rc[a] + (inth[a] & ~fr[a]))
                st = np.isin(tk[a], stop_a) & ~fr[a]
                if turn_end is not None and st.any():
                    for j in np.nonzero(st)[0]:
                        sl = a[j]
                        more = turn_end(int(rid[sl]), toks[rid[sl], :ln[sl]]) if ln[sl] < max_new else None
                        if more is not None and hasattr(more, "ready"):
                            wait[sl], parked[sl], owed = more, True, True
                            st[j] = False
                        elif more:
                            queue[sl] = list(more)
                            st[j] = False
                done = st | (ln[a] >= max_new)
                if capped:
                    over = inth[a] & (rc[a] >= budget[rid[a]]) & (budget[rid[a]] > 0) & ~done & ~parked[a]
                    for sl in a[over]:
                        if sl not in queue:
                            queue[sl] = [int(think[1])]            # its next token is </think>, not what it samples
                            n_forced[rid[sl]] += 1
                if not done.any():
                    break
                da = a[done]
                for sl in da:
                    queue.pop(sl, None)
                lens[rid[da]], ended[rid[da]] = ln[da], st[done]
                if on_done is not None:
                    for r_ in rid[da]:
                        on_done(int(r_))
                np.add.at(n_done, rid[da] // n, 1)
                np.add.at(sum_len, rid[da] // n, ln[da])
                k = min(len(da), N - qn)
                active[da[k:]] = False
                if len(da) > k:
                    self.live[torch.as_tensor(da[k:], device=dev)] = 0
                if k == 0:
                    break
                a = da[:k]
                rid[a], ln[a], fr[a] = take(k), 0, False
                rc[a], inth[a] = 0, True
                qn += k
                self.set_slots(torch.as_tensor(a, device=dev), torch.as_tensor(rid[a] // n, device=dev))
                tk[a], tl[a], te[a] = first(rid[a] // n)
                tv[a] = False
                fresh = True
            na = int(active.sum())
            if na == 0:
                break
            if qn >= N and na < shrink * self.B and self.B > 2:
                keep = np.nonzero(active)[0]
                kt = torch.as_tensor(keep, device=dev)
                self.compact(kt)
                queue = {int(np.searchsorted(keep, sl)): q for sl, q in queue.items()}
                wait = {int(np.searchsorted(keep, sl)): q for sl, q in wait.items()}
                held = {int(np.searchsorted(keep, sl)): q for sl, q in held.items()}
                ti, tv = ti[keep], tv[keep]
                rid, ln, tk, tl, te, fr, active = rid[keep], ln[keep], tk[keep], tl[keep], te[keep], fr[keep], active[keep]
                parked, gated = parked[keep], gated[keep]
                rc, inth = rc[keep], inth[keep]
                if gated.any():
                    self.live[torch.as_tensor(np.nonzero(gated)[0], device=dev)] = 0
                fresh = True
                n_compact += 1
            if owed or (active & ~parked).any():
                if fresh:
                    self.tok.copy_(torch.as_tensor(tk, device=dev))
                    fresh = False
                row_steps += self.B
                park_steps += int(gated.sum())
                steps += 1
                self.advance()
                tk, tl, te = self.tok.cpu().numpy(), self.lp.cpu().numpy(), self.ent.cpu().numpy()
                if routes:
                    ti, tv = self.idxrec.cpu().numpy(), np.ones(self.B, bool)
                fr = np.zeros(self.B, bool)
                for sl in list(queue):                             # fed tokens replace what the slot sampled
                    q = queue[sl]
                    tk[sl], tl[sl], te[sl], fr[sl] = q.pop(0), 0.0, 0.0, True
                    if not q:
                        del queue[sl]
                    fresh = True
                owed = False
            else:                                                  # every slot waits for a tool
                time.sleep(0.0005)
            if wait:                                               # results that came in; slots still waiting freeze
                on, off = [], []
                for sl in list(wait):
                    res = wait[sl].ready()
                    if res is None:
                        if not gated[sl]:
                            gated[sl] = True
                            off.append(sl)
                            if routes:
                                held[sl] = ti[sl].copy()           # (the frozen slot's later steps compute nothing of its own)
                        continue
                    res = list(res)
                    tk[sl], tl[sl], te[sl], fr[sl] = res[0], 0.0, 0.0, True
                    if routes and gated[sl]:
                        ti[sl], tv[sl] = held.pop(sl), True
                    if len(res) > 1:
                        queue[sl] = res[1:]
                    del wait[sl]
                    parked[sl] = False
                    fresh = True
                    if gated[sl]:
                        gated[sl] = False
                        on.append(sl)
                if off:
                    self.live[torch.as_tensor(off, device=dev)] = 0
                if on:
                    self.live[torch.as_tensor(on, device=dev)] = 1
            if progress and steps % progress == 0:
                print(f"    step {steps}: {na} of {self.B} slots going, {qn} of {N} rollouts started, {time.perf_counter() - t1:.0f} s", flush=True)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        stats = dict(rows=N, slots=B, prefill_s=t1 - t0, decode_s=t2 - t1, steps=steps, row_steps=row_steps, park_steps=park_steps, compactions=n_compact,
                     tokens=int(lens.sum()), ended=int(ended.sum()), mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        if arrays:
            return dict(tokens=toks, logprob=lps, entropy=ents, forced=forced, length=lens, ended=ended, think_forced=n_forced,
                        **(dict(routes=rts, route_ok=rok) if routes else {})), stats
        return [toks[j, :lens[j]].tolist() for j in range(N)], [lps[j, :lens[j]].tolist() for j in range(N)], stats

    def free(self):
        """Drop the slots' state and the step's buffers (the training pass needs the memory)."""
        self.graph = None
        for k in ("K", "V", "S", "hist", "snap", "X", "Hh", "A", "Y", "Gt", "lg", "cur", "Nrm", "Raw"):
            setattr(self, k, None)
        torch.cuda.empty_cache()
