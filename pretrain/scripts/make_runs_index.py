#!/usr/bin/env python3
"""run_logs/runs.json and run_logs/RUNS_TABLE.md: one entry per run, from the run lists and the logs.

Sources: results/archive/runs_before_mix_v2.json (runs to 28 Nov), results/live_runs.json (since), results/sft_runs.json
(SFT runs), page/rows.json (the names the user gave runs on the page), the step logs results/<id>.jsonl (or
results/sft/<id>.jsonl), the summaries logs/<id>.json and the config copies results/<id>.config.json.
Every number is read from a log; nothing is typed in. The question each run belongs to is the GROUPS rule below; the
reasoning and the decisions are in run_logs/RUNS.md (written by hand).

  python3 scripts/make_runs_index.py
"""
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_values import scrub  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "run_logs")


def J(p, default=None):
    p = os.path.join(HERE, p)
    if not os.path.exists(p):
        return default
    return json.load(open(p))


# (group title, rule on (id, name)); first match wins. Titles match the sections of RUNS.md.
GROUPS = [
    ("1 Codex-era baselines on comma_1b (23-24 Nov)", lambda i, n: i.startswith(("half14", "q14_")) or i == "m1124_114449"),
    ("2 Main config of 24 Nov: lr and per-module knobs", lambda i, n: i.startswith(("m1124_14", "m1124_15", "m1124_16", "m1124_17", "m1124_19"))),
    ("3 Architecture switches of 24 Nov (QK-norm, value gate, optimizer, experts)", lambda i, n: i.startswith(("m1124_2", "m1124_23"))),
    ("4 lr against run length (steps_horizon)", lambda i, n: i.startswith(("m1125_00", "m1125_01", "m1125_02"))),
    ("5 Weight decay (25 Nov)", lambda i, n: i.startswith("m1125_0940")),
    ("6 Corpus, embedding tables, AttnRes knob, GQA, init (25 Nov)", lambda i, n: i.startswith(("m1125_10", "m1125_13", "m1125_15", "m1125_163", "m1125_172"))),
    ("7 Batch size (batch_horizon)", lambda i, n: i.startswith(("m1125_18", "m1125_19"))),
    ("8 Long runs at 512 rows (25-26 Nov)", lambda i, n: i.startswith(("m1125_22", "m1126_00", "m1126_07", "m1126_09"))),
    ("9 mix_v1: lr, bigram, Engram, unembedding lr, cool-down shape, value gates (26 Nov)", lambda i, n: i.startswith("m1126_")),
    ("10 KDA layers (27 Nov)", lambda i, n: i.startswith(("m1127_00", "m1127_01", "m1127_02", "m1127_03", "m1127_04"))),
    ("11 Codex agent's 1,000-step sweeps of 27 Nov (lr, init, knobs, eps)", lambda i, n: n.startswith("1k ")),
    ("12 bs 512, 20,000 steps (27 Nov)", lambda i, n: i == "m1127_113642"),
    ("13 Tuned main, embedding norm, value-gate optimizer, Polar Express / NorMuon (27-28 Nov)", lambda i, n: i.startswith(("m1127_21", "m1127_23", "m1128_11"))),
    ("14 mix_v2: lr, AttnRes granularity (28 Nov)", lambda i, n: i.startswith(("m1128_17", "m1128_19", "m1128_21"))),
    ("15 16 layers and the SwiGLU bug (28-29 Nov)", lambda i, n: i.startswith(("m1128_22", "m1129_09", "m1129_11", "m1129_12"))),
    ("16 New main model: 256 experts, heads of 128 (29 Nov)", lambda i, n: i.startswith(("m1129_13", "m1129_15"))),
    ("17 The loop (29 Nov)", lambda i, n: i.startswith(("m1129_19", "m1129_21"))),
    ("18 The 10-hour run (30 Nov)", lambda i, n: i.startswith("m1130_")),
    ("19 SFT v1-v5 (30 Nov - 2 Dec)", lambda i, n: i.startswith("sft")),
    ("20 Quick tests for the mix_v3 run: wd, MTP, loops, 8k (7 Dec)", lambda i, n: i.startswith("m1207_09") or i.startswith("m1207_10")),
    ("21 The mix_v3 run: main, cooldown, SFT (7-9 Dec)", lambda i, n: i in ("m1207_145816", "m1208_161822", "m1209_073133")),
    ("22 The December run (23 Dec)", lambda i, n: i.startswith("m1223_")),
]

CFG_KEYS = ["n_layer", "d_model", "loops", "n_expert", "d_expert", "kda_ratio", "ctx", "batch_seqs", "total_steps", "lr",
            "steps_horizon", "batch_horizon", "warmup_steps", "decay_frac", "decay_start", "lr_floor", "weight_decay",
            "mtp", "bias_rate", "lr_mlp_knob", "lr_router_knob", "lr_emb_knob", "lr_attnres_knob", "lr_bias_knob",
            "init_std", "emb_std", "norm_eps", "block_sublayers", "rope_base", "doc_mask"]


def date_of(rid):
    m = re.match(r"m(\d\d)(\d\d)_(\d\d)(\d\d)", rid)
    return "2026-%s-%s %s:%s" % m.groups() if m else ""


def read_log(path):
    """Summary numbers of a train.py step log (or an SFT log)."""
    if not path or not os.path.exists(os.path.join(HERE, path)):
        return {}
    steps, evals, final, data = [], [], None, None
    for line in open(os.path.join(HERE, path)):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "loss" in r and "step" in r and "eval" not in r:
            steps.append(r)
        elif "eval" in r:
            evals.append(r["eval"])
        elif "final" in r:
            final = r["final"]
        elif "data" in r and data is None:
            data = r["data"]
    o = {}
    if steps:
        o["last_step"] = steps[-1]["step"]
        tail = [s["loss"] for s in steps[-100:] if isinstance(s.get("loss"), (int, float))]
        if tail:
            o["train_loss_last100"] = round(statistics.mean(tail), 4)
        mf = [s["mfu"] for s in steps if isinstance(s.get("mfu"), (int, float))]
        if len(mf) > 20:
            o["mfu_median"] = round(statistics.median(mf[10:]), 4)
        ts = [s["tok_s"] for s in steps if isinstance(s.get("tok_s"), (int, float))]
        if len(ts) > 20:
            o["tok_s_median"] = round(statistics.median(ts[10:]))
    if evals:
        e = evals[-1]
        o["eval_step"] = e.get("step")
        for k in ("val_bpb", "val_loss"):
            if isinstance(e.get(k), (int, float)):
                o[k] = round(e[k], 4)
        if isinstance(e.get("sets"), dict):
            o["val_sets"] = {k: round(v, 4) for k, v in e["sets"].items() if isinstance(v, (int, float))}
    if final:
        for k in ("val_bpb", "train_loss_last100", "train_bpb_last100", "steps"):
            if isinstance(final.get(k), (int, float)):
                o["final_" + k] = round(final[k], 4)
    if data:
        o["data"] = data.get("train") or data.get("folder")
    return o


def sft_log(path):
    if not os.path.exists(os.path.join(HERE, path)):
        return {}
    o, last_ev, last_tr = {}, None, None
    for line in open(os.path.join(HERE, path)):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "eval" or "val" in r or "eval" in r:
            last_ev = r
        elif "loss" in r:
            last_tr = r
    if last_tr:
        o["last_step"] = last_tr.get("step")
    if last_ev:
        o["last_eval"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in
                          (last_ev.get("eval", last_ev)).items() if not isinstance(v, (list, dict)) or k in ("val",)}
    return o


def main():
    names = (J("page/rows.json", {}) or {}).get("names", {})
    regs = [("archive", r) for r in J("results/archive/runs_before_mix_v2.json", [])] + \
           [("live", r) for r in J("results/live_runs.json", [])]
    runs = []
    for reg, r in regs:
        rid = r["id"]
        e = {"id": rid, "date": date_of(rid), "name": r.get("name", ""), "page_name": names.get(rid),
             "job": r.get("job"), "where": r.get("where", "olivia"), "overrides": r.get("overrides", []),
             "note": r.get("note")}
        cfg = r.get("cfg") or (J("results/%s.config.json" % rid) or {})
        if not cfg:
            s = J("logs/%s.json" % rid) or {}
            cfg = s.get("config") or {}
        flat = {}
        for v in cfg.values() if any(isinstance(v, dict) for v in cfg.values()) else [cfg]:
            if isinstance(v, dict):
                flat.update(v)
        if not flat:
            flat = cfg
        e["cfg"] = {k: flat[k] for k in CFG_KEYS if k in flat}
        log = r.get("log", rid)
        e.update(read_log("results/%s.jsonl" % log))
        s = J("logs/%s.json" % rid) or {}
        if isinstance(s.get("mfu"), dict):
            e["mfu_summary"] = {k: round(v, 4) for k, v in s["mfu"].items() if isinstance(v, (int, float))}
        if isinstance(s.get("steady_ms"), (int, float)):
            e["ms_per_step"] = round(s["steady_ms"], 1)
        if s.get("gpus"):
            e["gpus"] = s["gpus"]
        runs.append(e)
    for r in J("results/sft_runs.json", []):
        rid = r["id"]
        if any(x["id"] == rid for x in runs):
            next(x for x in runs if x["id"] == rid)["sft_page_name"] = r.get("name")
            continue
        e = {"id": rid, "date": "", "name": r.get("name", ""), "where": "birget"}
        e.update(sft_log("results/sft/%s.jsonl" % rid))
        runs.append(e)
    for e in runs:
        e["group"] = next((g for g, f in GROUPS if f(e["id"], e["name"] or "")), "other")
    # (private paths -> placeholders: the index is tracked; scripts/local_values.py)
    open(os.path.join(OUT, "runs.json"), "w").write(scrub(json.dumps(runs, indent=1)))

    L = ["# Every run, by question (generated by scripts/make_runs_index.py; the reasoning is in RUNS.md)", "",
         "Columns: lr = the config's `lr` (the rate of 5,200 steps of 64 rows; the run's rate is that times the length "
         "and batch factors, see RUNS.md); rows x ctx per step; steps reached / planned; train = mean training loss of the "
         "last 100 steps (nats per token); held-out = the last evaluation's headline bits per byte (corpora differ between "
         "groups: compare within a group); MFU = median per-step MFU of the active parameters as train.py logs it.", ""]
    for g, _ in GROUPS + [("other", None)]:
        rs = [e for e in runs if e["group"] == g]
        if not rs:
            continue
        L += ["## " + g, "", "| id | date | name | lr | rows x ctx | steps | train | held-out | MFU |", "|---|---|---|---|---|---|---|---|---|"]
        for e in rs:
            c = e.get("cfg", {})
            nm = (e["name"] or "").replace("|", "/")
            if e.get("page_name"):
                nm += " (page: %s)" % e["page_name"]
            rows = "%s x %s" % (c.get("batch_seqs", ""), c.get("ctx", "")) if c else ""
            st = "%s / %s" % (e.get("last_step", ""), c.get("total_steps", "")) if c else str(e.get("last_step", ""))
            vb = e.get("final_val_bpb", e.get("val_bpb", ""))
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                e["id"], e["date"][5:], nm, c.get("lr", ""), rows, st, e.get("train_loss_last100", ""), vb,
                ("%.1f%%" % (100 * e["mfu_median"])) if e.get("mfu_median") else ""))
        L.append("")
    open(os.path.join(OUT, "RUNS_TABLE.md"), "w").write("\n".join(L))
    print(len(runs), "runs;", {g: sum(e["group"] == g for e in runs) for g, _ in GROUPS + [("other", 0)]})


if __name__ == "__main__":
    main()
