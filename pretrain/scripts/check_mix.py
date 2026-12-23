"""The depth-mix CUDA kernels (src/cuda/moek.cu) against the same mix in fp32 PyTorch with autograd, for 1 to 17 sources.

  python3 scripts/check_mix.py          # d 1,024 (both kernels: one warp per row, four warps per row) and d 128
  python3 scripts/check_mix.py time     # also the time per call at d 1,024, both kernels

A depth mix: h = sum_i softmax_i(q . v_i / rms(v_i)) v_i, out = h / rms(h) * gain. The backward adds every source's
gradient into its gradient slot and gives the gradients of gain and q (pg, pw summed over the warps / groups)."""
import sys
import torch
import src.cuda_ext as C
from src.ref_model import depth_mix, rms_norm

dev, eps = "cuda", 1e-6
torch.manual_seed(0)


KIND = {"one": (99, 99), "four": (1, 1)}       # moek_set_split(forward, backward): from how many sources four warps per row


def run(d, S, N=4096, split="one"):
    C.lib().moek_set_split(*KIND[split])
    slots = list(range(S))
    out_slot, gslots = S, list(range(S + 1, 2 * S + 1))
    trunk = torch.empty(2 * S + 1, N, d, dtype=torch.bfloat16, device=dev)
    for i in range(S):                                              # sources of different sizes
        trunk[i] = (torch.randn(N, d, device=dev) * (0.5 + i % 4)).bfloat16()
    trunk[S + 1:] = (0.1 * torch.randn(S, N, d, device=dev)).bfloat16()       # gradient slots already holding something
    wg = 0.3 * torch.randn(d, device=dev)
    gain = 1 + 0.2 * torch.randn(d, device=dev)
    du = torch.randn(N, d, device=dev).bfloat16()
    scale = 0.5
    # reference (fp32 from the same bf16 values)
    src = [trunk[i].float().clone().requires_grad_(True) for i in range(S)]
    q, g = wg.clone().requires_grad_(True), gain.clone().requires_grad_(True)
    h, alpha = depth_mix(src, q, eps)
    out = rms_norm(h, g, eps)
    out.backward(du.float() * scale)
    # kernels
    MM = C.MIX_MAX
    al, rs, lg, rh = (torch.empty(N, MM, device=dev), torch.empty(N, MM, device=dev), torch.empty(N, MM, device=dev),
                      torch.empty(N, device=dev))
    o = trunk[out_slot]
    g0 = trunk[S + 1:].float().clone()
    C.mix_fwd(trunk, C.slot_array(slots), S, wg, gain, o, al, rs, lg, rh, eps)
    pg, pw = torch.empty(C.n_warps(N), d, device=dev), torch.empty(C.n_warps(N), d, device=dev)
    C.mix_bwd(trunk, C.slot_array(slots), C.slot_array(gslots), S, du, wg, gain, al, rs, lg, rh, pg, pw, scale, False)
    torch.cuda.synchronize()
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()
    res = dict(out=rel(o, out), alpha=rel(al[:, :S], alpha.t()),
               dsrc=max(rel(trunk[S + 1 + i].float() - g0[i], src[i].grad) for i in range(S)),
               dgain=rel(pg.sum(0), g.grad), dq=rel(pw.sum(0), q.grad))
    return res


def timed(d, S, N=32768, split="one", reps=20):
    C.lib().moek_set_split(*KIND[split])
    trunk = torch.randn(2 * S + 1, N, d, device=dev).bfloat16()
    wg, gain, du = 0.3 * torch.randn(d, device=dev), torch.ones(d, device=dev), torch.randn(N, d, device=dev).bfloat16()
    MM = C.MIX_MAX
    al, rs, lg, rh = (torch.empty(N, MM, device=dev), torch.empty(N, MM, device=dev), torch.empty(N, MM, device=dev),
                      torch.empty(N, device=dev))
    pg, pw = torch.empty(C.n_warps(N), d, device=dev), torch.empty(C.n_warps(N), d, device=dev)
    sl, gs = C.slot_array(range(S)), C.slot_array(range(S + 1, 2 * S + 1))
    f = lambda: C.mix_fwd(trunk, sl, S, wg, gain, trunk[S], al, rs, lg, rh, eps)
    b = lambda: C.mix_bwd(trunk, sl, gs, S, du, wg, gain, al, rs, lg, rh, pg, pw, 1.0, False)
    out = []
    for fn in (f, b):
        fn(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record(); torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1) / reps)
    # bytes: forward reads S rows and writes one; backward reads S rows, du, and reads and writes S gradient rows
    gbs = [(S + 1) * N * d * 2 / (out[0] * 1e-3) / 1e9, (3 * S + 1) * N * d * 2 / (out[1] * 1e-3) / 1e9]
    return out, gbs


ok = True
for d in (1024, 1280, 128):     # (d 1,280: five warps per row whatever the split)
    for S in (1, 2, 5, 9, 10, 13, 16, 17):
        for split in (("one", "four") if d == 1024 and S <= 13 else ("four",) if d == 1024 else ("one",)):
            r = run(d, S, split=split)
            good = r["out"] < 1e-2 and r["alpha"] < 1e-4 and r["dsrc"] < 2e-2 and r["dgain"] < 1e-3 and r["dq"] < 1e-3
            ok &= good
            kind = f"{split} warp{'s' if split == 'four' else ''} per row"
            print(f"d {d:5d}, {S:2d} sources ({kind:18s}): " + " | ".join(f"{k} {v:.1e}" for k, v in r.items())
                  + ("   ok" if good else "   FAIL"), flush=True)
if "time" in sys.argv[1:]:
    for S in (1, 3, 5, 7, 9, 13, 17):
        for split in (("one", "four") if S <= 13 else ("four",)):
            (tf, tb), (gf, gb) = timed(1024, S, split=split)
            kind = f"{split} warp{'s' if split == 'four' else ''} per row"
            print(f"time d 1024, {S:2d} sources, 32768 rows ({kind}): forward {tf:.3f} ms ({gf:.0f} GB/s), "
                  f"backward {tb:.3f} ms ({gb:.0f} GB/s)", flush=True)
C.lib().moek_set_split(8, 1)                    # back to the defaults of moek.cu
print("ok" if ok else "FAILED")
