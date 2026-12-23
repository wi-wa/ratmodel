"""Build the comparison page (aviz "sweeps_ablations_plots"): the runs on the corpus in use. Standard library only.

  python3 scripts/make_compare.py <out dir>

Inputs, all under results/:
  live_runs.json    the runs to show: [{id, name, job, log, slot, config, overrides, cfg}], log = results/<log>.jsonl;
                    scripts/launch.py adds a run here, with the copy of the config file and every value the run uses (cfg).
                    The runs before mix_v2 (28 Nov 2026) are in results/archive/ (the user: "archive all the old runs").
  live_states.json  optional {job id: Slurm state} written by scripts/track.py; a job that is not listed has ended
A run's row also carries its config (the config file as the run read it, and the fixed values), the tag of its data
and the completions of its visualization samples (the "sample" records of its log), for the two windows a row opens.
Writes <out dir>/index.html and <out dir>/data.json (loaded on first open and on refresh), and for every run whose log
has "mix" records (src/diag.py mix_stats) <out dir>/mix/<id>.json, which the row's third window loads when it is opened.
"""
import json, math, os, sys, time

sys.dont_write_bytecode = True
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
from src.config import FREE

DERIVED = ("d_model", "d_expert", "n_head")
res = os.path.join(here, "..", "results")
out_dir = sys.argv[1]
LN2 = math.log(2)
runs = []

# ---- MoE runs
manifest = json.load(open(os.path.join(res, "live_runs.json")))
sp = os.path.join(res, "live_states.json")
states = json.load(open(sp)) if os.path.exists(sp) else {}
n_running = n_queued = 0
for m in manifest:
    recs, final, prompts, points, mixes, data_rec, shift = [], None, None, [], [], None, 0.0
    path = os.path.join(res, m["log"] + ".jsonl")
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue                                    # a line still being written
            if "final" in r:
                final = r["final"]
            elif "bpb" in r:
                # a run that was restarted from a checkpoint (on Modal: when its container was taken away) repeats the
                # steps since that checkpoint: the later records count, and a clock that started anew goes on
                while recs and recs[-1]["step"] >= r["step"]:
                    recs.pop()
                if recs and r["t"] + shift < recs[-1]["t"]:
                    shift = recs[-1]["t"]
                r["t"] += shift
                recs.append(r)
            elif "sample_prompts" in r:
                prompts = r["sample_prompts"]
            elif "sample" in r:
                while points and points[-1]["step"] >= r["sample"]["step"]:
                    points.pop()
                points.append(r["sample"])
            elif "mix" in r and "alpha" in r["mix"]:
                while mixes and mixes[-1]["step"] >= r["mix"]["step"]:
                    mixes.pop()
                mixes.append(r["mix"])
            elif "data" in r:
                data_rec = r["data"]
    sl = states.get(str(m["job"]))
    # a run with its final record is finished, whatever Slurm still says about the job (it may be "COMPLETING")
    state = "finished" if final else "queued" if sl in ("PENDING", "CONFIGURING") else "running" if sl else "ended early"
    if sl == "TRACKING_PAUSED" and not final:
        state = "tracking paused"
    if os.path.exists(path) is False and not sl:
        state = "no log"
    n_running += state == "running"; n_queued += state == "queued"
    run = dict(id=m["id"], name=m["name"], kind="moe", state=state, slot=m.get("slot", 0), step=[], bpb=[], tok=[], t=[],
               final=None, val_bpb=None, steps_done=recs[-1]["step"] + 1 if recs else 0, total_steps=None, job_s=None,
               when=m.get("submitted"), gpus=m.get("gpus", 1))
    acc = 0
    for i in range(0, len(recs), 10):
        b = recs[i:i + 10]
        acc += sum(r["tokens"] for r in b)
        run["step"].append(b[-1]["step"] + 1)
        run["bpb"].append(round(sum(r["loss"] * r["tokens"] for r in b) / (LN2 * sum(r["bytes"] for r in b)), 5))
        run["tok"].append(acc)
        run["t"].append(round(b[-1]["t"], 1))
    if mixes:                                               # tracking of the attention residuals, for the row's third window
        run["mix"] = len(mixes)
        dst = os.path.join(out_dir, "mix", m["id"] + ".json")
        if not (state == "finished" and os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(path)):
            sb = int((m.get("cfg") or {}).get("block_sublayers", 4))
            n_mix = len(mixes[0]["alpha"])
            r3 = lambda rows: [[round(v, 3) for v in row] for row in rows]
            blob = dict(steps=[x["step"] + 1 for x in mixes],                 # steps done when the values were read
                        cur=[i < n_mix - 1 and i % sb > 0 for i in range(n_mix)],       # last source = the current pair's partial sum
                        qk=[[[round(min(h), 2), round(sum(h) / len(h), 2), round(max(h), 2)] for h in x["qk_temp"]] for x in mixes])
            for k in ("alpha", "alpha_std", "logit", "logit_std", "share"):
                blob[k] = [r3(x[k]) for x in mixes]
            blob["qk_layers"] = mixes[0]["attn_layers"]     # which layers the scales belong to
            if mixes[0].get("kda"):                         # per KDA layer [lowest head, mean, highest head] of each value
                # (a layer whose weights turned NaN: null, which the page shows as "NaN"; a bare NaN is not JSON)
                three = lambda rows: [[round(min(h), 3), round(sum(h) / len(h), 3), round(max(h), 3)] if all(math.isfinite(v) for v in h)
                                      else [None, None, None] for h in rows]
                blob["kda"] = dict(layers=mixes[0]["kda"]["layers"], **{k: [three(x["kda"][k]) for x in mixes] for k in ("beta", "decay", "ogate")})
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            # a value that is not a number (a KDA layer whose weights turned NaN, and what the mixes read from it) is
            # written as null: a bare NaN is not JSON, and the browser would refuse the whole file
            clean = lambda x: [clean(v) for v in x] if isinstance(x, list) else {k: clean(v) for k, v in x.items()} if isinstance(x, dict) \
                else None if isinstance(x, float) and not math.isfinite(x) else x
            with open(dst + ".tmp", "w") as fh:
                json.dump(clean(blob), fh, separators=(",", ":"), allow_nan=False)
            os.replace(dst + ".tmp", dst)
    if prompts:                                             # completions so far, for the row's "Samples" window
        run["samples"] = dict(prompts, points=points)
    conf = dict(job=m.get("job"), overrides=m.get("overrides") or [], submitted=m.get("submitted"),
                where=m.get("where", "olivia"))             # the machine it ran on (scripts/places.py)
    conf["file"] = json.load(open(os.path.join(here, "..", m["config"])))         # the config file as this run read it
    for values in conf["file"].values():                   # every value the run used (scripts/launch.py keeps them)
        values.update({k: m["cfg"][k] for k in values if k in m["cfg"]})           # command-line values win
    file_keys = {k for section in conf["file"].values() for k in section}
    conf["fixed"] = {k: v for k, v in m["cfg"].items() if k not in file_keys and k not in DERIVED and k != "total_steps"}
    conf["derived"] = {k: m["cfg"][k] for k in DERIVED if k in m["cfg"]}
    conf["data"] = tag = data_rec or m.get("data") or {}    # the run's own record of its data, else the tag in the run list
    run["config"] = conf
    run["source"] = (tag.get("train") or "").split("/")[0] or None
    if recs:
        run.update(total_steps=recs[-1]["total_steps"], job_s=recs[-1]["t"], final=sum(run["bpb"][-10:]) / len(run["bpb"][-10:]),
                   val_bpb=(final or {}).get("val_bpb"))
        if (final or {}).get("val_sets"):                   # a corpus of several sources: the held-out loss of each
            run["val_sets"] = final["val_sets"]             # (val_bpb is then the loss of the mix)
    # the length the run was set for, in minutes: what its step count takes at 64 rows of 4,096 per step on one GH200
    # (0.97 s per step after about 90 s of start-up; runs with other batch sizes are grouped by their step count too)
    took = (int(m["cfg"]["total_steps"]) * 0.97 + 90) / 60
    run["minutes"] = round(took, 1) if took < 9.95 else round(took)
    runs.append(run)

# a run that continues another one (launch.py resume=<id>@<step>, or the cooldown of 8 Dec 2026) also passes the page's
# filters that its predecessor passes: its corpus and run length are then its predecessor's too
by_id = {r["id"]: r for r in runs}
for m in manifest:
    prev = next((o.partition("=")[2].partition("@")[0] for o in m.get("overrides") or [] if o.startswith("resume=")), None)
    if m["id"] in by_id and prev in by_id:
        by_id[m["id"]].update(from_source=by_id[prev].get("source"), from_minutes=by_id[prev].get("minutes"))
n_done = sum(r["state"] == "finished" for r in runs)
going = n_running + n_queued
parts = ([f"{n_running} running"] if n_running else []) + ([f"{n_queued} queued"] if n_queued else []) + [f"{n_done} finished"]
data = dict(updated=time.strftime("%H:%M:%S UTC", time.gmtime()), status="running" if going else "finished",
            status_text=" · ".join(parts), runs=runs)
try:        # the reader's list (names, hidden and deleted rows, colours) as scripts/page_state.py holds it: the page
    data["rows"] = json.load(open(os.path.join(here, "..", "page", "rows.json")))      # shows this copy until that server answers
except (OSError, ValueError):
    pass
os.makedirs(out_dir, exist_ok=True)
blob = json.dumps(data)
html = open(os.path.join(here, "compare_template.html")).read()
for name, text in (("data.json", blob), ("index.html", html)):
    tmp = os.path.join(out_dir, name + ".tmp")
    open(tmp, "w").write(text)
    os.replace(tmp, os.path.join(out_dir, name))
print(f"wrote {out_dir}: {data['status_text']}; runs: " + ", ".join(f"{r['id']} {r['state']} {r['steps_done']}" for r in runs))
