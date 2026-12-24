"""Stage models/v0/post_rl for Hugging Face (run on Olivia's login node, python3 without extra packages).

    python3 stage_post_rl.py OUT_DIR LOGS_DIR STAGE_DIR COMMIT

For each chosen run: the final adapter (hard link), config.json, prompts.json, log.jsonl, the Slurm logs (node names
and cluster paths replaced), and one metrics.json for all of them with the per-step numbers and the held-out
evaluations (out/eval_<run>, out/eval_sft: `rl_train.py --eval_only`)."""
import glob, hashlib, json, os, re, shutil, sys

OUT, LOGS, STAGE, COMMIT = sys.argv[1:5]
RUNS = [("r3_mix4", "one gradient pass per step (REINFORCE)"), ("r3_mix4_2pass", "two passes per step (the second a PPO-clip step, clip 0.2)")]
START = "models/v0/sft/step_33208.pt"
STEP_KEYS = ["reward", "accuracy", "formatted", "accuracy_formatted", "penalty", "reward_trained", "entropy", "logprob", "length", "generated",
             "think_tokens", "think_forced", "cut", "groups_all_right", "groups_all_wrong", "groups_mixed", "lr", "grad_norm", "lp_gap",
             "delta_rms", "tokens", "train_tokens", "sample_s", "train_s", "step_s", "passes", "clipped_2", "kl_2", "ratio_dev_2"]
ENV_KEYS = ["reward", "accuracy", "formatted", "accuracy_formatted", "length", "generated", "think_tokens", "think_forced", "cut", "tool_rollouts",
            "groups_all_right", "groups_all_wrong", "groups_mixed", "level_mean", "levels", "level_reward", "family_reward", "kind_reward",
            "chat_level", "turns_right", "turns_total"]
EFFORTS = ["low", "medium", "high", "max"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scrub(text):
    text = re.sub(r"/cluster/(work/)?projects/[a-z0-9]+/[a-z0-9]+/", "<cluster>/", text)
    text = re.sub(r"\bgpu-\d+-\d+\b", "<node>", text)
    text = re.sub(r"from project [a-z0-9]+", "from project <project>", text)
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def records(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def step_row(r):
    row = {"step": r["step"], **{k: r[k] for k in STEP_KEYS if k in r}}
    row["efforts"] = {e: {k: r[f"{k}_{e}"] for k in ("reward", "generated", "penalty", "cut") if f"{k}_{e}" in r} for e in EFFORTS}
    row["envs"] = {n: {k: e[k] for k in ENV_KEYS if k in e} for n, e in r["envs"].items()}
    return row


def eval_row(folder):
    path = os.path.join(OUT, folder, "log.jsonl")
    ev = [r for r in records(path) if r.get("kind") == "eval"] if os.path.exists(path) else []
    return ev[-1] if ev else None


def mean(rows, f):
    v = [f(r) for r in rows]
    return sum(v) / len(v)


os.makedirs(STAGE, exist_ok=True)
metrics = {"start_checkpoint": START, "code": f"github.com/wi-wa/ratmodel commit {COMMIT}, folder evals_and_rl/rl_and_evals",
           "start_eval": eval_row("eval_sft"), "runs": {}}
table = []
for run, what in RUNS:
    src = os.path.join(OUT, run)
    recs = [r for r in records(os.path.join(src, "log.jsonl")) if r.get("kind") == "step"]
    step = recs[-1]["step"]
    dst = os.path.join(STAGE, f"{run}_step{step}")
    os.makedirs(os.path.join(dst, "slurm"), exist_ok=True)
    ad = os.path.join(dst, "adapter.pt")
    if os.path.exists(ad):
        os.remove(ad)
    try:
        os.link(os.path.join(src, "adapter.pt"), ad)
    except OSError:
        shutil.copy2(os.path.join(src, "adapter.pt"), ad)
    for f in ("log.jsonl", "prompts.json"):
        open(os.path.join(dst, f), "w").write(scrub(open(os.path.join(src, f)).read()))
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg = {"run": run, "step": step, "start_checkpoint": START, "adapter": "low-rank (LoRA), rank %d, 56 matrices, 917,504 parameters" % cfg["rank"], **cfg}
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=1)
    for f in sorted(glob.glob(os.path.join(LOGS, f"{run}-*.out"))):
        open(os.path.join(dst, "slurm", os.path.basename(f)), "w").write(scrub(open(f, errors="replace").read()))
    first, last = recs[:4], recs[-8:]
    ev = eval_row("eval_" + run)
    metrics["runs"][run] = {
        "what": what, "folder": os.path.basename(dst), "steps_done": step, "adapter_sha256": sha(ad), "adapter_bytes": os.path.getsize(ad),
        "train_first4": {"reward": mean(first, lambda r: r["reward"]), **{n: mean(first, lambda r: r["envs"][n]["reward"]) for n in recs[0]["envs"]}},
        "train_last8": {"reward": mean(last, lambda r: r["reward"]), **{n: mean(last, lambda r: r["envs"][n]["reward"]) for n in recs[0]["envs"]}},
        "eval": ev, "steps": [step_row(r) for r in recs]}
    table.append((run, step, os.path.basename(dst), metrics["runs"][run]))
json.dump(metrics, open(os.path.join(STAGE, "metrics.json"), "w"), indent=1)
print(json.dumps({"start_eval": metrics["start_eval"], **{run: {k: v for k, v in m.items() if k != "steps"} for run, _, _, m in table}}, indent=1))
