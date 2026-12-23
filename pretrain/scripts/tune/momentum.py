"""Exercise the sharded expert update, including gradient reuse and idle experts."""

import torch
from src import kernels as K
from src.optim import newton_schulz_tall


def verify(p, magnitude):
    d, h, e = 1280, 320, 256
    mu = 0.95
    shape = (e, d, p * h)
    grad = torch.randn(shape, device="cuda").mul_(magnitude)
    grad[0].zero_()
    saved = grad.clone()
    mom = torch.randn_like(grad, dtype=torch.bfloat16).mul_(magnitude)
    mom[0].zero_()
    active = torch.ones(e, dtype=torch.int32, device="cuda")
    active[::13] = 0
    active[0] = 1
    # Reference Nesterov step. Evaluate both multiply-adds before
    # the conversion to bf16. An idle expert keeps its momentum.
    next_m = torch.add(grad, mom.float(), alpha=mu)
    expect_u = torch.add(grad, next_m, alpha=mu).to(mom.dtype)
    expect_m = torch.where(active[:, None, None] > 0, next_m.to(mom.dtype), mom)
    del next_m
    expect_u = expect_u.reshape(e, d, h, p).permute(0, 3, 1, 2).reshape(e * p, d, h).contiguous()
    expect_ss = expect_u.float().square().sum((1, 2))
    u = torch.empty_like(expect_u)
    new = torch.empty_like(mom)
    first = None
    for i in range(12):
        new.copy_(mom)
        ss = K.muon_prep(grad, new, active, u, mu, p, clear=False)
        assert torch.equal(grad, saved)
        assert torch.equal(new, expect_m), (
            "momentum",
            p,
            (new != expect_m).sum().item(),
            (new - expect_m).abs().max().item(),
        )
        assert torch.equal(u, expect_u), (
            "Nesterov",
            p,
            (u != expect_u).sum().item(),
            (u - expect_u).abs().max().item(),
        )
        if first is not None:
            assert torch.equal(ss, first)
        else:
            first = ss.clone()
            torch.testing.assert_close(ss, expect_ss, atol=0, rtol=5e-7)
    # Reproduce the full size of an Olivia rank's five layers.
    x = u.repeat(5, 1, 1)
    n = ss.repeat(5)
    want = newton_schulz_tall(x, n, 5)
    got = newton_schulz_tall(x, n, 5, fast20=True)
    assert torch.isfinite(got).all()
    assert torch.equal(got, want), ("orthogonalization", p, (got != want).sum().item())
    print("momentum and 5 iterations matched", p, magnitude, len(x), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(391)
    for p in (2, 1):
        for magnitude in (1.0, 1e-8):
            verify(p, magnitude)
