"""Audit timing, semantics, step loss differences and held-out results from measure.sh.
Run from the project root with one baseline and one or more alternatives, all .json.
"""

import argparse
import json
import math
import statistics
from pathlib import Path
from src.config import from_file


def load(path):
    s = json.loads(path.read_text())
    trace = path.with_suffix(".jsonl")
    if trace.exists():
        records = [json.loads(r) for r in trace.read_text().splitlines()]
        s["log"] = [r for r in records if "step" in r and "loss" in r]
        s["held"] = [r["eval"] for r in records if "eval" in r]
        s["mix"] = [r["mix"] for r in records if "mix" in r]
    return s


def stats(s):
    c = s["config"]
    n = c["ctx"] * c["batch_seqs"]
    log = s["log"]
    assert s["final"]["steps"] == len(log)
    assert s["final"]["gpu_resyncs"] == 0
    assert s["gpus"] == 4
    assert [r["step"] for r in log] == list(range(len(log)))
    assert sum(r["tokens"] for r in log) == s["final"]["tokens"]
    assert s["steady_steps"] == len(log) - 3 and s["steady_steps"] > 1
    assert len(s["step_gb"]) == len(s["init_gb"]) == 4
    assert all(math.isfinite(x) and x > 0 for tag in ("step_gb", "init_gb") for x in s[tag])
    assert s["peak_mem_gb"] == max(s["step_gb"])
    assert c["micro_seqs"] == 4 and c["batch_seqs"] in (64, 128)
    assert all(r["sec"] > 0 and 0 < r["tokens"] <= n and r["bytes"] > 0 for r in log)
    base, _ = from_file(json.load(open("configs/main.json")), ["n_layer=20", "kv_ratio=5", "ctx=8192", "mtp=1"])
    for k in (
        "n_layer",
        "ctx",
        "vocab",
        "loops",
        "kv_ratio",
        "d_model",
        "n_head",
        "head_dim",
        "top_k",
        "always_on",
        "block_sublayers",
        "d_expert",
        "n_expert",
        "mtp",
        "gate_norm",
        "kda_ratio",
        "kda_head_dim",
        "kda_conv",
        "kda_floor",
        "mtp_hidden",
        "mtp_weight",
        "attn_gate",
        "attn_qgate",
        "attnres_norm",
        "doc_mask",
        "rope_base",
    ):
        assert c[k] == getattr(base, k), (k, c[k])
    steady = log[-s["steady_steps"] :]
    ts = [r["sec"] * 1e3 for r in steady]
    mfu = 6 * base.flop_params() * n / (4 * 989.4e9 * statistics.mean(ts))
    assert abs(statistics.mean(ts) - s["steady_ms"]) < 1e-5
    assert abs(n * 1e3 / statistics.mean(ts) - s["tok_s"]) < 1.0
    assert abs(mfu - s["mfu"]["active"]) < 1e-9
    assert s["n_micro"] * c["micro_seqs"] * 4 == c["batch_seqs"]
    assert all(math.isfinite(r[k]) for r in log for k in ["loss", "mtp_loss", "sec", "qk", "load_max"])
    assert all(abs(6 * base.flop_params() * n / (4 * 989.4e12 * r["sec"]) - r["mfu"]) < 1e-9 for r in log)
    for row in s.get("mix", []):
        kda = row["kda"]
        assert kda["layers"] == [l + 1 for l in base.kda_layers]
        for field in ("beta", "decay", "ogate"):
            assert len(kda[field]) == len(base.kda_layers)
            for l, v in zip(kda["layers"], kda[field]):
                assert len(v) == base.n_kda_head and all(0 < x <= 1 for x in v), (field, l, v)
        for field in ("alpha", "share"):
            assert len(row[field]) == 2 * base.n_virtual + 1
            assert all(abs(sum(x) - 1) < 0.001 for x in row[field]), field
    for ev in s.get("held", []):
        assert all(math.isfinite(ev[k]) for k in ("val_loss", "val_bpb"))
        assert all(math.isfinite(x) for x in ev.get("sets_loss", {}).values())
    goodput = sum(r["tokens"] for r in steady) * 1e3 / sum(ts)
    return dict(
        steps=len(log),
        timed=len(ts),
        rows=c["batch_seqs"],
        micro=c["micro_seqs"],
        step_ms=statistics.mean(ts),
        median_ms=statistics.median(ts),
        stdev_ms=statistics.stdev(ts),
        min_ms=min(ts),
        max_ms=max(ts),
        steps_at_target=sum(r["mfu"] >= 0.23 for r in steady),
        tps=s["tok_s"],
        mfu_pct=mfu * 100,
        mem_gb=s["peak_mem_gb"],
        init_gb=max(s["init_gb"]),
        target_ms=6 * base.flop_params() * n / (4 * 989.4e9 * 0.23),
        last_step_ms=ts[-1],
        timed_tokens=sum(r["tokens"] for r in steady),
        fwd_bwd_ms=s["fwdbwd_ms"],
        scored_tps=goodput,
        scored_mfu_pct=mfu * 100 * goodput / s["tok_s"],
        speed_32b_h=32e9 / s["tok_s"] / 3600,
        scored_32b_h=32e9 / goodput / 3600,
        idle_total=sum(r["idle"] for r in log),
        mix_checks=len(s.get("mix", [])),
        sm_mhz=(s.get("gpu") or {}).get("sm_clock_mean", 0),
        opt_ms=s["opt_ms"],
    )


def compare(a, b):
    ca, cb = a["config"], b["config"]
    changed = {k: (ca.get(k), cb.get(k)) for k in set(ca) | set(cb) if ca.get(k) != cb.get(k)}
    print("config difference", changed)
    assert a["data"] == b["data"] or ca["batch_seqs"] != cb["batch_seqs"]
    if ca["batch_seqs"] != cb["batch_seqs"]:
        print("different steps, timing comparison only")
        return {}
    for k in (
        "lr",
        "total_steps",
        "weight_decay",
        "bias_rate",
        "warmup_steps",
        "lr_rows",
        "lr_steps",
        "batch_horizon",
        "steps_horizon",
        "ns_steps",
        "muon_momentum",
        "adam_betas",
        "zero_init_out",
    ):
        assert k not in changed, k
    assert len(a["log"]) == len(b["log"])
    assert len(a.get("mix", [])) == len(b.get("mix", []))
    out = {}
    for k in ("loss", "mtp_loss", "qk", "load_max", "idle"):
        err = []
        for x, y in zip(a["log"], b["log"]):
            assert x["step"] == y["step"] and x["tokens"] == y["tokens"] and x["bytes"] == y["bytes"]
            assert x["lr"] == y["lr"]
            err.append(y[k] - x[k])
        out[k] = {"max_abs": max(map(abs, err)), "mean": statistics.mean(err), "last": err[-1]}
        print(f"{k:12} max absolute {max(map(abs, err)):.7g} mean {statistics.mean(err):.7g} last {err[-1]:.7g}")
    if a.get("mix"):
        # These are the trainer's rounded per-head means at matched steps.
        out["kda"] = {}
        for key in ("beta", "decay", "ogate"):
            values = []
            for x, y in zip(a["mix"], b["mix"]):
                assert x["step"] == y["step"]
                for u, v in zip(x["kda"][key], y["kda"][key]):
                    values.extend(zip(u, v))
            out["kda"][key] = dict(
                samples=len(values),
                baseline_min=min(x for x, y in values),
                baseline_max=max(x for x, y in values),
                new_min=min(y for x, y in values),
                new_max=max(y for x, y in values),
                max_abs=max(abs(y - x) for x, y in values),
            )
    if a.get("held"):
        assert len(a["held"]) == len(b["held"])
        for x, y in zip(a["held"], b["held"]):
            assert x["step"] == y["step"] and x["val_tokens"] == y["val_tokens"]
            assert set(x.get("sets_loss", {})) == set(y.get("sets_loss", {}))
            item = {"step": x["step"], "tokens": x["val_tokens"]}
            for key in ("val_bpb", "val_loss"):
                item[key] = dict(baseline=x[key], new=y[key], delta=y[key] - x[key])
            item["sets_delta"] = {k: y["sets_loss"][k] - v for k, v in x.get("sets_loss", {}).items()}
            print("held", item)
            out["held"] = item
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--quality", action="store_true", help="Require matching training and held-out losses, plus KDA checks"
    )
    args = p.parse_args()
    ref = load(args.files[0])
    failures = []
    table = {}
    for path in args.files:
        r = load(path)
        m = stats(r)
        print(path.stem, " ".join(k + "=%.5g" % v for k, v in m.items()))
        if args.quality:
            assert r["mix"] and r["held"][-1]["step"] == m["steps"]
            assert [x["step"] for x in r["mix"]] == sorted(set(range(0, m["steps"], 10)) | {m["steps"] - 1})
            assert r["config"]["batch_seqs"] == ref["config"]["batch_seqs"]
            for key in set(ref["config"]) | set(r["config"]):
                if key != "fast20":
                    assert r["config"][key] == ref["config"][key], key
            if r["data"]["train"] == "mix_v3_t8192/train_tokens.bin":
                assert len(r["held"][-1]["sets_loss"]) == 6
        if path != args.files[0]:
            d = m["deltas"] = compare(ref, r)
            if args.quality:
                for tag, value in (
                    ("max main", d["loss"]["max_abs"]),
                    ("max MTP", d["mtp_loss"]["max_abs"]),
                    ("held-out", abs(d["held"]["val_loss"]["delta"])),
                ):
                    if not value < 1e-4:
                        failures.append(f"{path.stem} {tag} difference {value:.8g} exceeds tolerance")
        table[path.stem] = m
    if args.out:
        args.out.write_text(json.dumps(table, indent=2, allow_nan=False))
    if failures:
        raise SystemExit("\n".join(failures))
