"""Build the SFT page (aviz "sweeps_ablations_plots", folder sft/): the runs of scripts/sft.py. Standard library only.

  python3 scripts/make_sft_page.py <out dir>        writes <out dir>/sft/index.html, data.json, samples.json

Inputs: results/sft_runs.json ([{id, name, where, log, session, note}], the runs to show; log = the log's path on the
machine) and results/sft/<id>.jsonl, the copies scripts/track.py keeps of those logs while the runs go;
results/sft_states.json ({id: "running"}, written by the tracker). Step records are averaged over 10 steps.
Hidden runs (the page's Hide button, 2 Dec 2026) are kept by scripts/page_state.py as "sft/<run id>" in page/rows.json's
"hidden", so every device agrees; a hidden run is left out of the charts, the key and the samples, and stays in the table.
"""
import json, os, sys, time

sys.dont_write_bytecode = True
here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", "results")
out = os.path.join(sys.argv[1], "sft")
reg = json.load(open(os.path.join(res, "sft_runs.json")))
sp = os.path.join(res, "sft_states.json")
states = json.load(open(sp)) if os.path.exists(sp) else {}
runs, samples = [], {}
prompts = __import__("runpy").run_path(os.path.join(here, "..", "src", "sft_prompts.py"))["PROMPTS"]   # sft.py's current ones
def read_train_log(path, m):
    """A run of scripts/train.py on an SFT corpus (m["format"] == "train", 9 Dec 2026: the SFT after the cooldown,
    m["from"] its first step): its log in the shape of scripts/sft.py's, steps counted from m["from"]. The SFT held-out
    loss is the set "agentic_asst" in nats per trained token (sets_loss), the pretraining one the run's headline bits
    per byte; the log's records before m["from"] (the earlier run's) are left out."""
    a, head, steps, evals, pts, summary, prompts = m["from"], None, [], [], {}, None, []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "sample_prompts" in r:          # (a new job's sampler: the samples before it are the earlier run's or prompts')
            prompts, pts = r["sample_prompts"]["prompts"], {}
        elif "eval" in r and r["eval"]["step"] >= a:
            e, sl = r["eval"], r["eval"].get("sets_loss") or {}
            sets = e.get("sets") or {}
            evals.append(dict(step=e["step"] - a, sft_val_loss=sl.get("agentic_asst", float("nan")), pre_val_bpb=e["val_bpb"],
                              pre_sets={k: v for k, v in sets.items() if k != "agentic_asst"},
                              sft_sets={k + " bpb": v for k, v in sets.items() if k in ("agentic_asst", "agentic")}))
        elif "sample" in r and r["sample"]["step"] >= a:
            pts[r["sample"]["step"] - a] = r["sample"]["out"]
        elif "final" in r:
            summary = r["final"]
        elif "loss" in r and "step" in r and r["step"] >= a:
            steps.append(dict(r, step=r["step"] - a))
    lr0 = steps[0]["lr"] if steps else None
    head = dict(total_steps=m.get("total"), lr=lr0, lr_factor=m.get("lr_factor"), ckpt=m.get("ckpt"), rows=m.get("rows"),
                prompts=prompts)
    return head, steps, evals, pts, summary


for m in reg:
    head, steps, evals, pts, summary = None, [], [], {}, None
    path = os.path.join(res, "sft", m["id"] + ".jsonl")
    if os.path.exists(path) and m.get("format") == "train":
        head, steps, evals, pts, summary = read_train_log(path, m)
    elif os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:                       # a line still being written
                continue
            if "sft" in r:
                head = r["sft"]
            elif "eval" in r:
                evals.append(r["eval"])
            elif "sample" in r:
                pts[r["sample"]["step"]] = r["sample"]["out"]
            elif "summary" in r:
                summary = r["summary"]
            elif "loss" in r:
                steps.append(r)

    g = [steps[i:i + 10] for i in range(0, len(steps), 10)]
    if g and len(g[-1]) < 10 and not summary:       # (a running run's last, partial group: left out until it is full)
        g = g[:-1]
    mean = lambda k: [round(sum(x[k] for x in c) / len(c), 5) for c in g]
    # the loss per trained token of a group: steps differ in trained tokens, so weighted by them
    wt = lambda x: x.get("trained_tokens") or x.get("tokens") or 1          # (sft.py: trained_tokens; train.py: tokens)
    lmean = lambda: [round(sum(x["loss"] * wt(x) for x in c) / sum(wt(x) for x in c), 5) for c in g]
    # finished: it wrote its summary; running: its session still runs (the tracker's last look); else it ended early
    state = "finished" if summary else "running" if states.get(m["id"]) == "running" else "stopped"
    last = steps[-1] if steps else {}
    run = dict(id=m["id"], name=m["name"], short=m.get("short"), note=m.get("note", ""), state=state, steps_done=len(steps),
               total=(head or {}).get("total_steps"), lr=(head or {}).get("lr"), lr_factor=(head or {}).get("lr_factor"),
               ckpt=os.path.basename((head or {}).get("ckpt") or ""), rows=(head or {}).get("rows"),
               x=[c[-1]["step"] + 1 for c in g], loss=lmean() if g else [], load=mean("load_max") if g else [],
               lrs=mean("lr") if g else [], mfu=round(sum(x["mfu"] for x in steps[-50:]) / len(steps[-50:]), 4) if steps else None,
               sec=round(sum(x["sec"] for x in steps[-50:]) / len(steps[-50:]), 3) if steps else None,
               load_now=round(sum(x["load_max"] for x in steps[-20:]) / len(steps[-20:]), 2) if steps else None,
               evals=[dict(step=e["step"], sft=None if e["sft_val_loss"] != e["sft_val_loss"] else round(e["sft_val_loss"], 5), pre=round(e["pre_val_bpb"], 5),
                           sets={k: round(v, 4) for k, v in e["pre_sets"].items()},
                           sft_sets={k: round(v, 4) for k, v in (e.get("sft_sets") or {}).items()}) for e in evals],
               summary=summary, sample_steps=sorted(pts))
    runs.append(run)
    # by prompt text, sampled completions only (no greedy on the page since 1 Dec)
    samples[m["id"]] = {str(k): {p: o.get("sampled", "") for p, o in zip((head or {}).get("prompts", []), v)} for k, v in pts.items()}
keep = set(prompts or [])
for rid in samples:
    samples[rid] = {k: {p: o for p, o in v.items() if p in keep} for k, v in samples[rid].items()}
    for r in runs:
        if r["id"] == rid:
            r["sample_steps"] = sorted(int(k) for k, v in samples[rid].items() if v)
data = dict(updated=time.strftime("%H:%M:%S UTC", time.gmtime()), runs=runs,
            going=sum(r["state"] in ("running", "starting") for r in runs))
try:        # the hidden runs (ids "sft/<run id>" in scripts/page_state.py's list, shared with the main page's rows): the
    hid = json.load(open(os.path.join(here, "..", "page", "rows.json"))).get("hidden", {})      # page shows this copy
    data["hidden"] = {k: 1 for k in hid if k.startswith("sft/")}                                 # until the server answers
except (OSError, ValueError):
    data["hidden"] = {}
os.makedirs(out, exist_ok=True)
for name, blob in (("data.json", json.dumps(data)), ("samples.json", json.dumps(dict(prompts=prompts or [], runs=samples))),
                   ("index.html", open(os.path.join(here, "sft_template.html")).read())):
    tmp = os.path.join(out, name + ".tmp")
    open(tmp, "w").write(blob)
    os.replace(tmp, os.path.join(out, name))
print(f"wrote {out}: " + ", ".join(f"{r['id']} {r['state']} {r['steps_done']}" for r in runs))
