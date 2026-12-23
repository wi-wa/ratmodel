"""Compare the reduced gradients on their actual owner. Run with --gpus 2 or 4. Add fa4 to measure the repeat error of nondeterministic FA4 backward."""
import sys
from src import parallel as dp
rank, world = dp.start()
assert world > 1
import torch
from src.config import from_overrides
from src.fast_model import FastModel
from src.optim import Optimizer

dp.init()
kwargs = dict(n_layer=4, d_model=1280, kv_ratio=5, n_expert=32, vocab=1024,
              ctx=512, mtp=1, zero_init_out=False)
ref = from_overrides([], **kwargs)
test = from_overrides([arg for arg in sys.argv[1:] if '=' in arg and not arg.startswith('--')], **kwargs)
torch.manual_seed(119 + rank)
batches = [torch.randint(0, ref.vocab, (2, 2, ref.ctx), device='cuda') for _ in range(3)]
lo, hi = dp.own_layers(ref)

def gradients(cfg, stream):
    model = FastModel(cfg, seed=51, attn_backend="sdpa" if "fa4" not in sys.argv else None)
    opt = Optimizer(model, cfg, own=(lo, hi))
    dp.shard_experts(model, opt, stream=stream)
    for step, (tok, tgt) in enumerate(batches):
        valid = torch.ones_like(tok, dtype=torch.bool)
        valid[:, -1] = False
        if step + 1 == len(batches):
            model.layer_done = lambda layer: dp.reduce_layer(model, layer)
        model.forward_backward(tok, tgt, len(batches)*tok.numel()*world, mtp_valid=valid)
    model.layer_done = None
    dp.finish_step(model, torch.zeros((), dtype=torch.int64, device='cuda'))
    assert torch.isfinite(model.kda_track).all()
    assert (model.kda_track > 0).all()
    values = {k: model.acc[k].clone() if stream else model.acc[k][lo:hi].clone() for k in dp.EXPERT}
    opt.step()
    dp.gather(model)
    model.refresh_derived(skip=dp.derived_skip())
    assert not dp.check(model, opt)
    for k in dp.EXPERT:
        assert torch.isfinite(model.master[k]).all() and torch.isfinite(opt.mom[k]).all()
    return values

# Control the attention backward order to isolate the effect of sharding.
if "fa4" not in sys.argv:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
a = gradients(ref, False)
a2 = gradients(ref, False)
b = gradients(test, True)
ok = True
for k in dp.EXPERT:
    rep = (a[k]-a2[k]).flatten(1).norm(dim=1) / a[k].flatten(1).norm(dim=1).clamp_min(1e-30)
    err = (a[k] - b[k]).flatten(1).norm(dim=1) / a[k].flatten(1).norm(dim=1).clamp_min(1e-30)
    print(f'rank {rank} layers {lo}:{hi} {k} relative gradient errors {err.tolist()} repeat {rep.tolist()}')
    ok &= bool((err < 1e-4).all())
print("ok" if ok else "discrepancy")
dp.close()
assert ok
