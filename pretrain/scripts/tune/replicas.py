"""Four GPUs. Exercise the full expert transfers without training or saving files."""

from types import SimpleNamespace

from src import parallel as dp


def main():
    rank, world = dp.start()
    assert world == 4
    import torch
    from src.config import from_overrides

    dp.init()
    dp.expert_shard = True
    c = from_overrides(["n_layer=20", "kv_ratio=5", "fast20=1", "mtp=1", "kda_segments=-1"])
    lo, hi = dp.own_layers(c)
    assert hi - lo == 5 and lo == 5 * rank
    device = "cuda"
    refresh = []
    master = {"w_o": torch.zeros((20, 1280, 1280), device=device)}
    work = {}
    mom = {}
    expected = {}
    model = SimpleNamespace(
        cfg=c,
        work=work,
        master=master,
        expert_off=lo,
        bias=torch.zeros(20, 256, device=device),
        refresh_derived=lambda skip: refresh.append(skip),
    )
    opt = SimpleNamespace(mom=mom, sharded=True, adam={})
    # Generate identical, nonconstant expected values directly on each GPU.
    torch.manual_seed(9317)
    for k, width in zip(dp.EXPERT, (640, 320)):
        shape = (20, 256, 1280, width)
        x = torch.randint(-128, 128, shape, device=device, dtype=torch.bfloat16)
        expected[k] = x
        work[k] = torch.empty_like(x)
        master[k] = x[lo:hi].float()
        mom[k] = x[lo:hi].neg()
    assert work["w_gu"].numel() > 2**31

    for iteration in range(3):
        # Poison all unowned rows, including the leaf of the >2^31-entry table.
        # Test the fallback, partial overlap, then both early all-gathers.
        master["w_o"].fill_(float("nan"))
        master["w_o"][lo:hi].fill_(rank + iteration)
        for i, k in enumerate(dp.EXPERT):
            x = work[k]
            x.fill_(float("nan"))
            expected[k].neg_()
            x[lo:hi].copy_(expected[k][lo:hi])
            if i < iteration:
                dp.publish(model, k)
        dp.gather(model)
        assert not getattr(model, "_publishing", {})
        for k in dp.EXPERT:
            assert torch.equal(work[k], expected[k])
        for i, y in enumerate(master["w_o"]):
            assert (y == i // 5 + iteration).all()
        assert not dp.check(model, opt)
        if not rank:
            print("all entries matched, early publishes", iteration, flush=True)

    # Detect and repair one damaged non-owner copy per matrix, including
    # the last element of w_gu. Perturb the replicated bias separately.
    if rank == 1:
        work["w_gu"].view(-1)[-1] += 4
        work["w_d"].view(-1)[0] -= 4
        model.bias[1, 7] += 1
    corrected = dp.check(model, opt)
    assert {a for a, _ in corrected} == {"working copy of w_gu", "working copy of w_d", "router bias"}, corrected
    assert refresh == ([dp.EXPERT] if rank else [])
    assert all(torch.equal(work[k], expected[k]) for k in dp.EXPERT)
    assert not model.bias.count_nonzero() and not dp.check(model, opt)
    assert dp.resyncs == 1
    if not rank:
        print("injected faults repaired", flush=True)

    # Test the same gathering operations used before a checkpoint. Validate
    # every master and momentum row in CPU output order, without file I/O.
    dp.gather(model, opt.mom)
    full, full_mom = dp.expert_full(model, opt)
    if rank:
        assert full is None and full_mom is None
    else:
        for k in dp.EXPERT:
            assert full[k].dtype == torch.float32 and full_mom[k].dtype == torch.bfloat16
            for l in range(20):
                assert torch.equal(full[k][l].to(device), -expected[k][l].float())
                assert torch.equal(full_mom[k][l].to(device), expected[k][l])
        print("checkpoint assembly matched all 20 layers, no files written", flush=True)
    torch.distributed.barrier()
    dp.close()


if __name__ == "__main__":
    main()
