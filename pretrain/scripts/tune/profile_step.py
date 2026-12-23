"""Profile a step of the ordinary trainer by timestamping its existing stage boundaries.
All ranks, no sync between labels. No model source changes. The first three steps
warm up. Profile steps 4-5, then take uninstrumented reference times.
"""

import os
import json
from collections import defaultdict
from pathlib import Path
import sys
import torch
from src import fast_model, parallel, optim


class Events:
    def __init__(self):
        self.events = []
        self.active = False
        self.n = 0
        self.micro = -1
        self.traces = []

    def mark(self, name):
        if self.active:
            evt = torch.cuda.Event(enable_timing=True)
            evt.record()
            self.events.append((self.micro, name, evt))

    def start(self):
        if self.micro < 0:
            self.active = self.n in (3, 4)
            self.mark("start")
        self.micro += 1
        self.mark("next_micro")

    def finish(self):
        if self.active:
            self.mark("parallel.gather")
            self.events[-1][-1].synchronize()
            lines = []
            for (_, _, prev), (micro, name, evt) in zip(self.events, self.events[1:]):
                lines.append([micro, name, prev.elapsed_time(evt)])
            self.traces.append(lines)
            path = Path(f"{sys.argv[sys.argv.index('--out') + 1]}.events{parallel.RANK}")
            path.write_text(json.dumps(self.traces))
            if not parallel.RANK:
                totals = defaultdict(float)
                for micro, name, dt in lines:
                    totals[name] += dt
                print(f"CUDA events step {self.n + 1} total {sum(totals.values()):.3f} ms")
                print(
                    " ".join(f"{name}={value:.3f}" for name, value in sorted(totals.items(), key=lambda x: -x[1])),
                    flush=True,
                )
            self.events = []
        self.active = False
        self.n += 1
        self.micro = -1


stamps = Events()


def wrap(cls, key, *, before=None, after=None):
    original = getattr(cls, key)

    def call(*args, **kw):
        if before:
            before()
        result = original(*args, **kw)
        if after:
            after()
        return result

    setattr(cls, key, call)


fast_model.FastModel._toc = lambda self, name: stamps.mark(name)
optim.Optimizer._toc = lambda self, name: stamps.mark("opt." + name)
wrap(fast_model.FastModel, "forward_backward", before=stamps.start)
wrap(parallel, "finish_step", after=lambda: stamps.mark("parallel.finish"))
wrap(optim.Optimizer, "step", before=lambda: stamps.mark("pre_step"))
wrap(parallel, "gather", after=stamps.finish)

# Keep argv[0] so parallel.start() brings other ranks through these same hooks.
entry = Path(__file__).resolve().parents[1] / "train.py"
exec(compile(entry.read_text(), str(entry), "exec"), {"__file__": str(entry), "__name__": "__main__"})
