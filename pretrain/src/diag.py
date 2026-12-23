"""Diagnostics behind the analysis of the short runs (scripts/train.py --diag "0,50,..."):

  adam_grad_stats   how large this step's Adam-group gradients are next to adam_eps
  adam_state_stats  how much adam_eps damps the Adam step, from the second moments
  state_stats       scales of the depth-mix sources, the mixing weights, weight scales, router common mode

and the record a run writes every --track_every steps (no extra forward pass):

  mix_stats         per depth mix: the logits and weights of its sources over the tokens of the last micro-batch,
                    and the attention scale of every head
"""
import torch


def _rms(x):
    return float(x.float().square().mean().sqrt())


def _sample(x, n=1_000_000):
    x = x.flatten()
    return x if x.numel() <= n else x[torch.randint(0, x.numel(), (n,), device=x.device)]


@torch.no_grad()
def mix_stats(model, cfg):
    """Block attention residuals, from what the CUDA mix kernel kept of the last micro-batch (training rows, about
    1.7% of them padding). One entry per mix in sublayer order (attn 1, mlp 1, attn 2, .., then the output mix), each a
    list over that mix's sources (the embedding, the finished pairs, then the current pair's partial sum if any):

      logit, logit_std   mean and spread over tokens of dot(Dq, v / rms(v)); all zero at the start
      alpha, alpha_std   mean and spread over tokens of the softmax weight; 1 / (number of sources) at the start
      share              the source's part of the mixed vector, weight times size: mean(alpha * rms(v)), normalised
    qk_temp [layer][head]: attention scale times sqrt(head_dim), the largest logit that head can produce.
    vgate, vgate_std [layer][head] (with cfg.attn_gate): mean and spread over tokens of the value gate.
    These three have one entry per grouped-query attention layer: attn_layers names the layers (from 1).
    kda (a model with KDA layers): layers (from 1), and per layer and head the means over tokens of the write
    strength (beta), of the decay per token (decay: over the head's key dimensions too; with the kernels the 16th root
    of each 16-token chunk's decay, with the layer in PyTorch every token's) and of the output gate (ogate: over its
    value dimensions too)."""
    r4 = lambda t: [round(v, 4) for v in t.tolist()]
    out = dict(attn_layers=[l + 1 for l in cfg.gqa_layers])
    if "qk_scale" in model.master:
        out["qk_temp"] = [r4(row) for row in model.master["qk_scale"] * cfg.head_dim ** 0.5]
    else:
        out.update(qk_temp=[], attn_layers=[])
    if cfg.kda_layers:
        out["kda"] = dict(layers=[l + 1 for l in cfg.kda_layers], beta=[r4(row) for row in model.kda_track[:, 0]],
                          decay=[r4(row) for row in model.kda_track[:, 1]], ogate=[r4(row) for row in model.kda_track[:, 2]])
    if cfg.attn_gate and cfg.gqa_layers:
        out.update(vgate=[r4(row) for row in model.vg_mean], vgate_std=[r4(row) for row in model.vg_std])
    if cfg.attn_qgate and cfg.gqa_layers:      # the query-side gate, per layer and query head
        out.update(qgate=[r4(row) for row in model.qg_mean], qgate_std=[r4(row) for row in model.qg_std])
    if not hasattr(model, "sv_alpha"):                       # the Triton mix kernels keep nothing
        return out
    for k in ("logit", "logit_std", "alpha", "alpha_std", "share"):
        out[k] = []
    for sub in range(2 * cfg.n_virtual + 1):           # every depth mix of the unrolled model (a looped layer: one per pass)
        ns = model.n_src[sub]
        a, lg, rs = model.sv_alpha[sub][:, :ns], model.sv_lg[sub][:, :ns], model.sv_rs[sub][:, :ns]
        c = (a / rs).mean(0)
        out["logit"].append(r4(lg.mean(0))); out["logit_std"].append(r4(lg.std(0)))
        out["alpha"].append(r4(a.mean(0))); out["alpha_std"].append(r4(a.std(0)))
        out["share"].append(r4(c / c.sum()))
    return out


@torch.no_grad()
def adam_grad_stats(model, cfg):
    """Call before the optimizer step: model.acc holds this step's gradients."""
    out = {}
    for name in ("wte", "lm_head", "gains", "final") + (("qk_scale",) if "qk_scale" in model.acc else ()):
        g = model.acc[name].float()
        if name in ("wte", "lm_head"):
            g = g[g.abs().amax(1) > 0]                       # rows that received gradient in this step
        el = _sample(g.abs())
        if el.numel() == 0 or float(el.max()) == 0:              # no gradient at all (first step)
            out[name] = dict(rows=int(g.shape[0]), abs_p10=0.0, abs_p50=0.0, abs_p90=0.0, frac_below_eps=1.0)
            continue
        q = torch.quantile(el, torch.tensor([0.1, 0.5, 0.9], device=el.device)).tolist()
        out[name] = dict(rows=int(g.shape[0]), abs_p10=q[0], abs_p50=q[1], abs_p90=q[2],
                         frac_below_eps=float((el < cfg.adam_eps).float().mean()))
    return out


@torch.no_grad()
def adam_state_stats(opt, cfg):
    """Call after the optimizer step: sqrt(v_hat) / (sqrt(v_hat) + eps) is the share of the nominal Adam step taken."""
    out = {}
    b2, t = cfg.adam_betas[1], opt.step_idx
    for name in ("wte", "lm_head", "gains", "final") + (("qk_scale",) if "qk_scale" in opt.adam else ()):
        v = opt.adam[name][1]
        r = (_sample(v) / (1 - b2 ** t)).sqrt()
        r = r[r > 0]
        if r.numel() == 0:
            out[name] = dict(sqrt_v_p50=0.0, step_share_mean=0.0, step_share_p10=0.0)
            continue
        share = r / (r + cfg.adam_eps)
        out[name] = dict(sqrt_v_p50=float(r.median()), step_share_mean=float(share.mean()),
                         step_share_p10=float(torch.quantile(share, 0.1)))
    return out


@torch.no_grad()
def state_stats(model, cfg, x, y, mask):
    """Forward-only pass on a fixed batch, then read the activations. Call with clean accumulators."""
    model.forward_backward(x, y, backward=False, mask=mask)
    tr, d, L = model.trunk, cfg.d_model, cfg.n_layer
    m = {**model.master, **{k: model.work[k] for k in getattr(model, "sharded_keys", ())}}    # (expert sharding)
    n = min(x.numel(), 16384)
    out = dict(loss=float(model.loss_sum.item()) / model.n_tokens)
    out["src_rms"] = [round(_rms(tr[model.slot_b[i]][:n]), 4) for i in range(cfg.n_blocks + 1)]
    mixes = []
    Lv, sched = cfg.n_virtual, cfg.schedule
    for sub in range(2 * Lv + 1):
        ns = model.n_src[sub]
        a = model.sv_alpha[sub][:n, :ns]
        r = torch.stack([tr[s][:n].float().square().mean(-1).sqrt() for s in model.src_slots[sub][:ns].tolist()], 1)
        c = (a * r).mean(0)
        mixes.append(dict(alpha=[round(v, 3) for v in a.mean(0).tolist()], share=[round(v, 3) for v in (c / c.sum()).tolist()]))
    out["mix"] = mixes                                       # per mix: mean weight per source, and its share of the mixed vector
    g = m["gains"]
    qkv = m["w_qkv"] if "w_qkv" in m else m["kda_w"][:, :3 * d]         # (a model of KDA layers only: theirs)
    out["w_rms"] = dict(wte=_rms(m["wte"]), lm_head=_rms(m["lm_head"]), w_q=_rms(qkv[:, :d]),
                        w_kv=_rms(qkv[:, d:]), w_o=_rms(m["w_o"]), w_gu=_rms(m["w_gu"][0]), w_d=_rms(m["w_d"][0]),
                        w_gu_last=_rms(m["w_gu"][L - 1]), w_d_last=_rms(m["w_d"][L - 1]), router=_rms(m["router"]),
                        pre_gain=float(g[:, [0, 2]].mean()), query=_rms(g[:, [1, 3]]), final_query=_rms(m["final"][1]))
    router = {}
    for v in sorted({0, Lv // 2, Lv - 1}):                    # (layer passes; the router of the pass's layer)
        l = sched[v]
        u = tr[model.slot_u[2 * v + 1]][:8192].float()
        lg = u @ m["router"][l].t()
        router[v] = dict(common_std=float(lg.mean(0).std()), token_std=float(lg.std(0).mean()), bias_std=float(model.bias[l, cfg.always_on:].std()),
                         u_mean_share=float(u.mean(0).square().sum() / u.square().sum(1).mean()))
    out["router"] = router               # common_std: spread of the per-expert mean logit; token_std: spread over tokens
    # every sublayer's own output (the partial sums' differences) and input: rms, and the share of the mean over tokens
    # (a part common to all tokens) in its mean square; w_o / w_d: per layer rms and largest singular value
    subs = []
    for sub in range(2 * Lv):
        nb, j = sub // cfg.block_sublayers + 1, sub % cfg.block_sublayers + 1
        o = tr[model.slot_p[(nb, j)]][:n].float()
        if j > 1:
            o = o - tr[model.slot_p[(nb, j - 1)]][:n].float()
        u = tr[model.slot_u[sub]][:n].float()
        cm = lambda t: float(t.mean(0).square().sum() / t.square().sum(1).mean().clamp_min(1e-30))
        subs.append(dict(out_rms=round(_rms(o), 4), out_common=round(cm(o), 4), in_common=round(cm(u), 4)))
    out["sub"] = subs
    out["w_o"] = [(round(_rms(w), 5), round(float(torch.linalg.matrix_norm(w.float(), 2)), 4)) for w in m["w_o"]]
    out["w_d_on"] = [(round(_rms(w), 5), round(float(torch.linalg.matrix_norm(w.float(), 2)), 4)) for w in m["w_d"][:, 0]] \
        if m["w_d"].dim() == 4 else []
    model.zero_grad(skip=("w_gu", "w_d"))
    return out
