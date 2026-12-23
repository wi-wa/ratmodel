"""Summarise the event outputs from profile_step.py or micro.py, all times in ms.
Examples:
 python3 scripts/tune/breakdown.py results/tune/start/profile.json
 python3 scripts/tune/breakdown.py results/tune/micro.json
 python3 scripts/tune/breakdown.py results/tune/micro.trace.json.gz
"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import gzip
import json
import sys
import re


def group(label):
    # The optimizer's attention+router update is a step operation.
    # Only the per-token expert stages below belong in routing.
    if label.startswith(("opt.", "parallel.", "pre_step")):
        return "step overhead"
    return (
        "MoE products"
        if label.startswith(("moe.gemm", "moe.dW", "moe.dX", "moe.recompute"))
        else "routing"
        if "rout" in label
        else "MoE pointwise"
        if label.startswith("moe")
        else "KDA recurrence"
        if label.startswith("kda.recurrence")
        else "KDA projections"
        if label.startswith(("kda.proj", "kda.recompute", "kda.out_"))
        else "KDA other"
        if label.startswith(("kda.", "cell."))
        else "GQA"
        if label.startswith("attn")
        else "depth mix"
        if label.startswith(("mix", "gain_grads"))
        else "heads & embedding"
        if label.startswith(("embed", "lm", "mtp"))
        else "step overhead"
    )


def analyze(path):
    r = json.loads(path.read_text())
    totals, micros = [], []
    if "traces" in r:
        times = r["times"]
        print(f"{path} unprofiled median {median(times):.2f} ms, mean {mean(times):.2f} ms")
        for micro in r["traces"]:
            sample = Counter()
            for key, ms in micro:
                sample[key] += ms
            micros.append(sample)
            totals.append(sample)
        n_micro = 1
    else:
        n_micro = r["n_micro"]
        if "log" not in r:
            # For runs with validation the trainer keeps the step log in JSONL.
            records = map(json.loads, path.with_suffix(".jsonl").read_text().splitlines())
            r["log"] = [row for row in records if "loss" in row and "step" in row]
            assert len(r["log"]) == r["final"]["steps"]
        wall = [s["sec"] * 1e3 for s in r["log"]]
        print(f"{path} step times", " ".join(f"{x:.2f}" for x in wall))
        for i in range(r["gpus"]):
            traces = json.loads(Path(str(path) + ".events" + str(i)).read_text())
            for j, trace in enumerate(traces):
                sample = Counter()
                breakdown = [Counter() for _ in range(n_micro)]
                for m, key, ms in trace:
                    if key.startswith(("parallel.", "pre_step", "opt.")):
                        m = -1
                    sample[key] += ms
                    if m != -1:
                        breakdown[m][key] += ms
                totals.append(sample)
                micros.extend(breakdown)
                print(
                    f"rank {i}, sample {j}, step {sample.total():7.2f} ms, micros",
                    " ".join(f"{x.total():.2f}" for x in breakdown),
                )
    times = sum(totals, Counter())
    print("                             ms/step  ms/micro   step %")

    def show(key, ms):
        print(
            f"{key:>27} {ms / len(totals):8.2f} {ms / len(totals) / n_micro:8.2f}  {100 * ms / times.total():5.2f}"
        )

    agg = Counter()
    for key, ms in times.most_common():
        show(key, ms)
        agg[group(key)] += ms
    print()
    for key, ms in agg.most_common():
        show(key, ms)
    show("total", times.total())


def kernels(path):
    with gzip.open(path) as f:
        tr = json.load(f)["traceEvents"]
    dur, calls = Counter(), Counter()
    evs = sorted(
        [e for e in tr if e.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy") and e.get("dur")],
        key=lambda x: x["ts"],
    )
    if not evs:
        return
    holes = Counter()
    for i, e in enumerate(evs):
        name = e["name"]
        a = e["args"]
        name = re.sub("^void ", "", name)
        if "vectorized_elementwise_kernel" in name or "elementwise_kernel" in name:
            name = name[:135]
        elif "cute" in name:
            name = name[:140]
        else:
            name = name[:115]
        grid = str(tuple(a.get("grid", []))) if a.get("grid") else ""
        key = name + " " + grid
        calls[key] += 1
        dur[key] += e["dur"] * 0.001
        if i > 0:
            last = evs[i - 1]
            dt = e["ts"] - last["ts"] - last["dur"]
            if dt > 10:
                holes[key] += dt * 0.001
    print(
        f"{path} {len(evs)} launches, total GPU {dur.total():.3f} ms, span {(evs[-1]['ts'] + evs[-1]['dur'] - evs[0]['ts']) * 0.001:.3f} ms"
    )
    print("   ms    calls     us/launch")
    for key, ms in dur.most_common(80):
        print(f"{ms:7.3f} {calls[key]:6} {ms * 1000 / calls[key]:10.3f}   {key}")
    print("gaps >10us, ms before launch", holes.total())
    for key, ms in holes.most_common(10):
        print(f"{ms:7.3f} {key}")


def stages(traces, mapper=lambda x: x):
    d = Counter()
    for t in traces:
        for key, time in t:
            d[mapper(key)] += time / len(traces)
    return d


def variants(path):
    data = json.loads(path.read_text())
    cases = list(data)
    print("      micro, ms             " + " ".join("%10s" % n for n in cases))
    print("%27s" % "median" + " ".join(f"{median(vals['times']):10.3f}" for vals in data.values()))
    for mapper in (group, None):
        reports = [stages(x["traces"], mapper or (lambda x: x)) for x in data.values()]
        if not reports:
            continue
        keys = sum(reports, Counter())
        for key in [k for k, _ in keys.most_common()] + ["total"]:
            values = [v.total() if key == "total" else v[key] for v in reports]
            print("%27s" % key + "".join("%11.3f" % v for v in values))
        print()


def timeline(path):
    """GPU interval unions. Count concurrent kernels only once. CUPTI clocks are us."""
    with gzip.open(path) as f:
        tr = json.load(f)["traceEvents"]
    evs = [
        (e["ts"], e["ts"] + e["dur"], int("nccl" in e["name"].lower()))
        for e in tr
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("dur")
    ]
    edges = sorted([(x, 1, i) for x, y, i in evs] + [(y, -1, i) for x, y, i in evs])
    if not edges:
        print("no CUPTI GPU data")
        return
    duration = Counter()
    active = [0, 0]
    prev = edges[0][0]
    for t, change, i in edges:
        key = "overlap" if all(active) else ("compute" if active[0] else ("NCCL" if active[1] else "gap"))
        duration[key] += (t - prev) / 1000
        active[i] += change
        prev = t
    print("interval union %.3f ms" % duration.total(), dict(duration))


if __name__ == "__main__":
    for src in sys.argv[1:]:
        path = Path(src)
        if src.endswith(".gz"):
            timeline(path)
            kernels(path)
        elif "config" in json.loads(path.read_text()):
            analyze(path)
        else:
            variants(path)
