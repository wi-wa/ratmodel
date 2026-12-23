"""Paired gradient and all-layer health checks, using the same weights, inputs and masks.
No optimizer or MFU. Run without --fa4 for a control using math SDPA with checkpointing
to hold the full attention scores of just one layer pass at a time.
"""

import argparse
import json
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
import synthetic
from src.config import from_file
from src.parallel import EXPERT


def err(a, b):
    a, b = a.float(), b.float()
    d = (a - b).flatten()
    scale = a.norm().clamp_min(1e-25)
    return torch.stack([d.norm() / scale, d.abs().max(), a.norm(), b.norm(), (d != 0).sum().float() / d.numel()])


def setup():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--fa4", action="store_true")
    parser.add_argument("--row-math", action="store_true", help="Use math SDPA one row and KV head at a time")
    parser.add_argument(
        "--deterministic", action="store_true", help="use FA4 deterministic backward on both sides"
    )
    parser.add_argument("--micros", type=int, default=1)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--seed", type=int, default=925)
    parser.add_argument("--out", default="results/tune/compare")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def measure():
    args = setup()
    if args.row_math and (args.fa4 or args.deterministic or args.replay):
        raise ValueError("Choose either row-wise math SDPA or an FA4 comparison")
    if args.replay:
        args.fa4 = True
    if args.deterministic:
        from flash_attn.cute import interface
        import functools

        bwd = interface._flash_attn_bwd
        interface._flash_attn_bwd = functools.wraps(bwd)(functools.partial(bwd, deterministic=True))
        args.fa4 = True
    base = [
        "n_layer=20",
        "kv_ratio=5",
        "ctx=8192",
        "micro_seqs=" + str(args.rows),
        "mtp=1",
        "batch_seqs=128",
        "kda_segments=-1",
        "zero_init_out=0",
    ]

    def config(flags):
        return from_file(json.load(open("configs/main.json")), base + flags)[0]

    cfg = config([])
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    torch.cuda.init()
    model = synthetic.build(cfg, seed=args.seed, nonzero=True, attn_backend=None if args.fa4 else "sdpa")
    if not args.fa4:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        sdpa = model._flash

        class MathGroup(torch.autograd.Function):
            # A full score tensor need only fit one KV head of one row.
            # Recompute with math SDPA for each backward, including the
            # second independent reference. No attention derivatives shared.
            @staticmethod
            def forward(ctx, q, k, v):
                ctx.save_for_backward(q, k, v)
                return sdpa(q, k, v)

            @staticmethod
            def backward(ctx, grad):
                with torch.enable_grad():
                    operands = [t.detach().requires_grad_() for t in ctx.saved_tensors]
                    output = sdpa(*operands)
                    return torch.autograd.grad(output, operands, grad)

        def independent(q, k, v):
            # Rows attend only within the 8192 positions of that row.
            # A KV head serves a contiguous group of five query heads.
            if not args.row_math:
                return checkpoint(sdpa, q, k, v, use_reentrant=False, preserve_rng_state=False)
            out = []
            for qr, kr, vr in zip(q.split(1), k.split(1), v.split(1)):
                groups = zip(qr.split(cfg.kv_ratio, dim=2), kr.split(1, dim=2), vr.split(1, dim=2))
                out.append(torch.cat([MathGroup.apply(*t) for t in groups], dim=2))
            return torch.cat(out)

        model._flash = independent
    tokens, targets = torch.randint(cfg.vocab, (2, args.rows, cfg.ctx), device="cuda")
    valid = torch.ones_like(tokens, dtype=torch.bool)
    valid[:, -17:] = False
    valid[:, ::467] = False
    mtp = valid & valid.roll(-1, 1)
    n = cfg.ctx * cfg.batch_seqs - 201
    from src import diag
    from src.fast20 import Fast20Model

    batches = [
        (tokens.roll(s * 463, 1), targets.roll(s * 331, 1), valid.roll(s, 0).flatten(), mtp.roll(s, 0))
        for s in range(args.micros)
    ]
    # Quack's first autotune can launch gemm_add_inplace many times
    # into layer 19. Discard the cold call before the A/A and A/B tests.
    model.zero_grad()
    model.forward_backward(tokens, targets, n, mask=valid.flatten(), mtp_valid=mtp)
    torch.cuda.synchronize()
    if args.replay:
        from replay import FixedAttention

        control = FixedAttention(len(model.gvi) * getattr(args, "micros", 1))

    def memory(label):
        import gc

        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(
            "MiB after",
            label,
            "allocated/reserved/nonallocator/free",
            *[
                round(x / 2**20)
                for x in [
                    torch.cuda.memory_allocated(),
                    torch.cuda.memory_reserved(),
                    total - free - torch.cuda.memory_reserved(),
                    free,
                ]
            ],
            flush=True,
        )

    def run(flags):
        nonlocal model
        if flags:
            # Share the fixture, including the exact same nonzero weights.
            # Building both 25 GB gradient stacks would not fit.
            candidate = Fast20Model.__new__(Fast20Model)
            candidate.__dict__.update(model.__dict__)
            model = candidate
        torch.cuda.reset_peak_memory_stats()
        model.cfg = config(flags)
        model.refresh_derived(skip=EXPERT)
        torch.cuda.empty_cache()
        model.zero_grad()
        if flags:
            for k in EXPERT:
                model.acc[k].fill_(float("nan"))
            model.reset_after_step()
        model.track_gate_stats = True
        if args.row_math:
            memory("start")
        for j, (x, y, ma, mv) in enumerate(batches):
            model.forward_backward(x, y, n, mask=ma, mtp_valid=mv)
            if args.row_math:
                memory(j + 1)
        if args.replay:
            control.finish()
        assert (torch.isfinite(model.kda_track) & (model.kda_track > 0)).all()
        assert model.kda_track.numel() == len(cfg.kda_layers) * 3 * cfg.n_kda_head
        assert model.n_tokens == args.micros * int(valid.sum()) and model.mtp_tokens == args.micros * int(
            mtp.sum()
        )
        metrics = {
            "loss": model.loss_sum.item() / model.n_tokens,
            "mtp": model.mtp_loss_sum.item() / model.mtp_tokens,
            "mem": torch.cuda.max_memory_allocated() / 1e9,
        }
        print("metrics", metrics, flush=True)
        return metrics

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    a = run([])
    mix = diag.mix_stats(model, cfg)

    def host_copy(t):
        if args.row_math:
            return torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True).copy_(t)
        return t.cpu()

    ref = {k: host_copy(v) for k, v in model.acc.items()}
    count = model.counts.clone()
    track = model.kda_track.clone()
    passed = True
    obj = dict(
        baseline=a,
        rows=args.rows,
        micros=args.micros,
        seed=args.seed,
        fa4=args.fa4,
        replay=args.replay,
        row_math=args.row_math,
        deterministic=args.deterministic,
        results={},
    )
    for entry in ["repeat:", "fast:fast20=1"]:
        name, opts = entry.split(":", 1)
        flags = opts.split(",") if opts else []
        print(name, flags, flush=True)
        b = run(flags)
        assert mix == diag.mix_stats(model, cfg), "last-micro statistics changed"
        b["count_l1"] = int((count - model.counts).abs().sum())
        b["kda_track_max"] = float((track - model.kda_track).abs().max())
        b["loss_delta"] = b["loss"] - a["loss"]
        b["mtp_delta"] = b["mtp"] - a["mtp"]
        print("delta", b)
        b["grad"] = {}
        for k, v in ref.items():
            now = model.acc[k]
            # Chunk the expert stack by layer to cap temporary storage.
            layers = k in EXPERT or (v.ndim >= 2 and k not in ("wte", "lm_head", "final"))
            if layers:
                rows = torch.stack([err(x.to(device=now.device), y) for x, y in zip(v, now)])
            else:
                rows = err(v.to(device=now.device), now)[None]
            assert torch.isfinite(rows).all(), k
            maxerr = float(rows[:, 0].max())
            b["grad"][k] = rows.tolist()
            print(
                f"{k:12s} max relative {maxerr:.6g}  max absolute {rows[:, 1].max().item():.5g}  "
                f"min norm {rows[:, 3].min().item():.5g}  changed {rows[:, 4].mean().item():.5g}",
                flush=True,
            )
            assert not ((rows[:, 2] > 0) & (rows[:, 3] == 0)).any(), (k, "layer went silent")
            if args.strict and maxerr >= 1e-4:
                passed = False
        if args.strict and (b["count_l1"] or b["kda_track_max"] > 1e-6):
            passed = False
        obj["results"][name] = b
        out.with_suffix(".json").write_text(json.dumps(obj, indent=1))
        passed &= abs(b["loss_delta"]) < 1e-4 and abs(b["mtp_delta"]) < 1e-4
    assert passed
    print("comparison complete")


if __name__ == "__main__":
    measure()
