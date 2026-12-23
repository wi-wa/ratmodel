"""KDA recomputation (cfg.recompute) changes nothing: one micro-batch's loss and gradients with and without it, same
weights and tokens, at the main widths (d_model 1,024; 4 layers looped, 8 layers without the loop). The kernels'
atomic sums do not repeat exactly and cuBLAS may pick other kernels for the recomputed products (other memory), so
the gradients may differ at the bf16 noise level: at most 3x the difference of the same micro-batch twice without
recomputation, or 5e-3 (29 Nov: up to 2.5e-3 in kda_f2 of the looped model; 40 training steps with and without it
agree to 1e-4 in the loss).

  python3 scripts/check_recompute.py"""
import torch
from src.config import Config
from src.fast_model import FastModel

torch.manual_seed(0)
ok = True
for n_layer, loops, B in ((4, 3, 2), (8, 1, 2)):
    cfg = Config(n_layer=n_layer, d_model=1024, loops=loops, ctx=512)
    model = FastModel(cfg, seed=1)
    for k in ("w_o", "w_d"):                       # out-projections start at zero (zero_init_out): small ones instead
        model.master[k].normal_(0, 0.002)
    model.refresh_derived()
    tok = torch.randint(0, cfg.vocab, (B, cfg.ctx), device="cuda")
    tgt = torch.randint(0, cfg.vocab, (B, cfg.ctx), device="cuda")
    runs = []
    for rc in (False, False, True, True):
        cfg.recompute = rc
        model.zero_grad()
        model.forward_backward(tok, tgt)
        torch.cuda.synchronize()
        runs.append(({k: v.clone() for k, v in model.acc.items()}, float(model.loss_sum)))
    rel = lambda a, b: {k: ((a[k] - b[k]).norm() / b[k].norm().clamp_min(1e-30)).item() for k in b}
    noise = rel(runs[1][0], runs[0][0])
    for j in (2, 3):
        diff = rel(runs[j][0], runs[0][0])
        worst = max(diff, key=lambda k: diff[k] - 3 * noise[k])
        good = all(diff[k] <= max(3 * noise[k], 5e-3) for k in diff) and runs[j][1] == runs[0][1]
        ok &= good
        print(f"{n_layer} layers, loops {loops}, with recompute: loss {runs[j][1]:.6f} vs {runs[0][1]:.6f}; worst {worst}: "
              f"{diff[worst]:.1e} (twice without: {noise[worst]:.1e}); largest without: {max(noise.values()):.1e}"
              + ("   ok" if good else "   FAIL"), flush=True)
print("ok" if ok else "FAILED")
