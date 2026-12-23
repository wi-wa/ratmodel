"""Paired test only. Require every tensor entering FA4 backward to be
identical to the first run, then return that run's gradients. Differences in
atomics inside FA4 otherwise make even the A/A control diverge. No trainer
or timing code imports this file."""

import functools
import torch


class FixedAttention:
    def __init__(self, expected):
        from flash_attn.cute import interface

        self.expected = expected
        self.saved = []
        self.step = 0
        bwd = interface._flash_attn_bwd

        @functools.wraps(bwd)
        def fixed(*args, **opts):
            assert len(args) == 6 and opts == dict(causal=True)
            item = self.step
            self.step += 1
            assert item < expected
            if len(self.saved) == item:
                y = bwd(*args, **opts)[:3]
                self.saved.append(([x.cpu() for x in args], [x.cpu() for x in y]))
                return y
            inputs, grads = self.saved[item]
            for name, x, base in zip(("q", "k", "v", "o", "do", "lse"), args, inputs):
                now = x.cpu()
                if not torch.equal(now, base):
                    raise AssertionError(
                        (
                            item,
                            name,
                            "inputs differ",
                            int((base != now).sum()),
                            (base.float() - now.float()).abs().max().item(),
                        )
                    )
            return tuple(t.to(args[0].device) for t in grads)

        interface._flash_attn_bwd = fixed

    def finish(self):
        assert self.step == len(self.saved) == self.expected
        print(self.step, "FA4 backward calls checked", flush=True)
        self.step = 0
