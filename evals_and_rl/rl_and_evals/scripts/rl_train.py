"""On-policy REINFORCE with a per-problem baseline, low-rank adapters (rl/lora.py), one GPU.

Every step: --prompts problems x --n rollouts sampled from the current weights (rl/sampler2.py, continuous batching),
reward per rollout (the problem's environment, rl/env.py), advantage = reward - the mean reward of the problem's
rollouts (no division by their spread), loss = -sum over generated tokens of advantage * log p(token) / (generated
tokens of the step), one Adam step on the adapters, adapters merged into the weights. Problems whose rollouts all got
the same reward have no gradient and skip the training pass. No KL term, no importance ratio: the rollouts are used once.

--env names the environments (rl/mix.py), comma-separated; a step's problems are split evenly over them. The default
is the mix shell,tasks,lwbench: MATH with the shell tool (may use it; reward = correct), the procedural shell tasks, and
lesswrongbench. Every environment has a fixed held-out test set that training never draws from; --eval_every k
evaluates on all of them every k steps (default: never).

All settings come from master_config.json (a flag overrides one for a run; the run's settings are written to
DIR/config.json).
Thinking effort (config "efforts"; --no_effort for none): each environment's problems go round the effort words, said
after " think" (rl/mix.py: " think low", " think medium", " think high", " think max"). Each word has a cost per token
the model generated (reasoning, tool calls, answer; not the tool results): reward - cost * tokens (a negative cost is a
bonus). A problem whose rollouts all have the same reward before that penalty is a
zero-advantage group as before and is not trained on. The log's "reward" is the reward before the penalty
("reward_trained": after it).

  scripts/run.sh python3 scripts/rl_train.py --out DIR        (run.sh sets the machine's checkpoint and tokenizer)

Writes DIR/log.jsonl (a line per step and per evaluation; "envs": the same numbers per environment), DIR/adapter.pt
(every step; --resume continues from it), DIR/rollouts_step<k>.jsonl (--keep_rollouts: the rollouts of 4 problems per
environment of some steps, to read).
"""
import argparse, gc, json, math, os, sys, time
import numpy as np
import torch
from src.sample import Tokenizer
from rl.sampler import load_weights
from rl.sampler2 import Sampler2
from rl.rl_model import RLModel, TRAIN
from rl.lora import Lora
from rl.mix import make
from rl.pack import pack, docs_info

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.environ.get("RL_CKPT")); ap.add_argument("--tokenizer", default=os.environ.get("RL_TOKENIZER"))
ap.add_argument("--out", required=True)
ap.add_argument("--env", default="shell,tasks,lwbench", help="environments, comma-separated: math, calc (MATH with a calculator), shell (MATH with a "
                "sandboxed shell), tasks (the procedural shell tasks of rl/tasks.py), lwbench (lesswrongbench)")
ap.add_argument("--data", default=DATA, help="folder with math_train.jsonl, math500.jsonl, lwbench.jsonl")
ap.add_argument("--lwbench", default="", help="lwbench.jsonl (default: in --data)")
ap.add_argument("--prompts", type=int, default=256); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--steps", type=int, default=128); ap.add_argument("--max_new", type=int, default=4096)
ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--warmup", type=int, default=10, help="steps over which the learning rate rises linearly to --lr")
ap.add_argument("--betas", default="0.8,0.98", help="Adam"); ap.add_argument("--eps", type=float, default=1e-8)
ap.add_argument("--grad_clip", type=float, default=0.5, help="the gradient of all trained parameters is scaled down to this norm (0: off)")
ap.add_argument("--alpha", type=float, default=0.0, help="adapter scale (0: sqrt(d / rank))")
ap.add_argument("--rank", type=int, default=8, help="adapter rank")
ap.add_argument("--slots", type=int, default=1024); ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--eval_per", type=int, default=4, help="tasks: test tasks per family and level"); ap.add_argument("--level", type=int, default=1, help="tasks: the level every family starts at")
ap.add_argument("--shell_timeout", type=int, default=10, help="shell, tasks: seconds a command may run"); ap.add_argument("--shell_chars", type=int, default=1500, help="shell, tasks: characters of a command's output the model gets")
ap.add_argument("--tool_def", default="short", help="calc: the tool definition (rl/env.py CalcEnv.DEFS)"); ap.add_argument("--hint", default="", help="text added to the user message (tool environments)")
ap.add_argument("--shrink", type=float, default=0.75)
ap.add_argument("--no_must_half", dest="must_half", action="store_false", default=False, help="(the default)")
ap.add_argument("--must_half", action="store_true", default=False, help="calc, shell: the first half of a step's problems are told they must use the tool (reward (used + correct) / 2). Off by default: reward = correct")
ap.add_argument("--train", default="", help="not used: the data is found in --data (kept so that older command lines still run)"); ap.add_argument("--test", default="")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--resume", action="store_true")
ap.add_argument("--efforts", type=json.loads, default=None, help='thinking efforts and what a generated token costs at each, as JSON: '
                '{"low": 3e-4, "medium": 1e-4, "high": 0, "max": -1e-4} (negative: a bonus); {} for no efforts')
ap.add_argument("--budgets", type=json.loads, default=None, help='per thinking effort [reasoning tokens a turn may have, turns a rollout may have], as JSON: '
                '{"low": [256, 8], "max": [2048, 32]}: at the first </think> is fed in; a rollout whose last allowed turn ends in a tool call is over (reward 0); {} for none')
ap.add_argument("--curriculum", type=json.loads, default=None, help='tasks: {"up": 0.7, "down": 0.05, "patience": 3, "at_level": 0.7}: a family\'s level rises after '
                "patience steps with reward above up at that level and falls after patience steps below down; at_level: share of its tasks at its level (the rest: half one below, half one above)")
ap.add_argument("--no_effort", dest="efforts", action="store_const", const={}, help="without thinking efforts")
ap.add_argument("--passes", type=int, default=1, help="optimizer steps on a step's rollouts: the first is REINFORCE, the others PPO-clip steps (train_pass)")
ap.add_argument("--clip", type=float, default=0.2, help="--passes > 1: the ratio's clip range")
ap.add_argument("--eval_every", type=int, default=0, help="evaluate on the test sets every this many steps and at the end (0: never)"); ap.add_argument("--eval_problems", type=int, default=500, help="test problems per environment (math, calc, shell, lwbench)")
ap.add_argument("--eval_n", type=int, default=4, help="sampled rollouts per test problem (plus one near-greedy)")
ap.add_argument("--rows", type=int, default=12, help="rows of --row_tokens per micro-batch of the training pass")
ap.add_argument("--row_tokens", type=int, default=5120)
ap.add_argument("--max_prompt", type=int, default=1024, help="problems with longer prompts are left out")
ap.add_argument("--expert_replay", type=int, default=1, help="1: the sampler records the experts every token was computed with and the training pass uses the same ones (0: the trainer routes on its own)")
ap.add_argument("--save_every", type=int, default=4, help="every this many steps the adapter is also copied to adapter_step<k>.pt (0: never)")
ap.add_argument("--max_lp_gap", type=float, default=0.15, help="a step whose mean |trainer - sampler| log-probability gap is above this is not trained on (0: off)")
ap.add_argument("--gap_dump", default="", help="(a check) write the first step's per-token sampler and trainer log-probabilities of every rollout to this .npz and stop, without an update")
ap.add_argument("--keep_rollouts", type=int, default=4, help="every this many steps the rollouts of 4 problems per environment are written (0: never)")
ap.add_argument("--no_train", action="store_true", help="sample and score only"); ap.add_argument("--one_step", action="store_true", help="one step from where the run is (tests)");
ap.add_argument("--eval_only", action="store_true", help="evaluate where the run is (with --resume: its adapter) and stop"); ap.add_argument("--eval_effort", default="", help="the thinking effort of the test problems (none by default)"); ap.add_argument("--profile", action="store_true")
# Everything that determines a run is in master_config.json (beside rl/ and scripts/); a flag on the command line
# overrides its value for that run. Not in it: where things are on a machine (--ckpt, --tokenizer, --data, --out).
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--config", default=os.path.join(CODE, "master_config.json"))
MACHINE = {"ckpt", "tokenizer", "out", "data", "lwbench", "resume", "config", "gap_dump", "train", "test", "no_train", "one_step", "eval_only", "eval_effort", "profile", "help"}
KEYS = {x.dest for x in ap._actions} - MACHINE
master_cfg = {k: v for k, v in json.load(open(ap.parse_known_args()[0].config)).items() if not k.startswith("_")}
assert set(master_cfg) == KEYS, f"master config: missing {sorted(KEYS - set(master_cfg))}, unknown {sorted(set(master_cfg) - KEYS)}"
ap.set_defaults(**master_cfg)
a = ap.parse_args()
a.lwbench = a.lwbench or os.path.join(a.data, "lwbench.jsonl")
assert a.max_prompt + a.max_new <= a.row_tokens, "--row_tokens must hold --max_prompt + --max_new"
os.makedirs(a.out, exist_ok=True)
run_cfg = {k: getattr(a, k) for k in sorted(KEYS)}
json.dump(run_cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)       # the settings this run really has
changed = {k: v for k, v in run_cfg.items() if v != master_cfg[k]}
print("config:", a.config, "| overridden on the command line:", changed or "nothing", flush=True)
dev = "cuda"
t0 = time.perf_counter()
base = {}
master, bias, cfg, config_json = load_weights(a.ckpt, base=base, keep=TRAIN)
tok = Tokenizer(json.load(open(a.tokenizer)))
stop = {tok.eos, tok.special["<end_of_turn>"]}
THINK_END, THINK, ASSISTANT, TOOL_END = (tok.special[k] for k in ("</think>", "<think>", "<assistant>", "</tool>"))
env = make(a.env, a)
NAMES = env.names
PEAK = {8: 312e12}.get(torch.cuda.get_device_capability()[0], 989.4e12)   # dense bf16 peak, FLOP/s: A100, else H100 / H200 / GH200
N_ACT = cfg.flop_params()
sampler = Sampler2(master, bias, cfg)
model = RLModel(master, bias, cfg)
model.profile = a.profile
lora = Lora(cfg, base, master, alpha=a.alpha or None, seed=a.seed, lr=a.lr, rank=a.rank, betas=tuple(float(x) for x in a.betas.split(",")), eps=a.eps)
print(f"weights in {time.perf_counter() - t0:.0f} s; {len(lora.where)} adapted matrices, {lora.n_params():,} parameters, rank {lora.rank}, alpha {lora.alpha:.1f}; "
      f"static memory {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB", flush=True)


def tokens(p):
    """The problem with its prompt's tokens."""
    p["ids"] = tok.encode(env.prompt(p))
    assert len(p["ids"]) + a.max_new <= a.row_tokens, "raise --row_tokens or lower --max_new"
    return p


env.test_effort = a.eval_effort
env.setup(tok.encode, a.max_prompt)
test = [tokens(p) for p in env.test_problems()]
for name, e in env.envs.items():
    print(f"{name}: {env.share(a.prompts)[name]} problems a step; {e.describe()}" + (f"; tool definition {e.defs}" if e.tools else ""), flush=True)
log_path = os.path.join(a.out, "log.jsonl")
ad_path = os.path.join(a.out, "adapter.pt")
step0 = 0
if a.resume and os.path.exists(ad_path):
    st = torch.load(ad_path, weights_only=False)
    lora.load(st["lora"]); step0 = st["step"]
    lora.merge(); sampler.refresh()
    print(f"resumed at step {step0}", flush=True)
elif os.path.exists(log_path):
    os.remove(log_path)
if a.one_step:
    a.steps = step0 + 1
done_recs = [json.loads(l) for l in open(log_path)] if os.path.exists(log_path) else []
for r_ in done_recs:                                               # (--resume: what the environments keep between steps)
    if r_.get("kind") == "step" and r_["step"] <= step0:
        for name, e in env.envs.items():
            e.load_state(r_.get("envs", {}).get(name, {}))


def write(rec):
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def last_turn(t):
    """Where the rollout's last assistant turn begins in its tokens (0, or after the <assistant><think> fed last)."""
    w = np.nonzero(t == ASSISTANT)[0]
    return int(w[-1]) + 2 if len(w) else 0


def turn_end_for(probs, n, used, turn_budget=None, turn_out=None):
    if not env.tools:
        return None
    seen = np.zeros(len(probs) * n, np.int64)                    # turns that ended in a tool call, per rollout

    def f(r, toks):
        turn = toks[last_turn(toks):]
        call = TOOL_END in turn
        if not call and not getattr(env.of(probs[r // n]), "every_turn", False):   # (no decoding for a turn without a tool call; chat reads every turn)
            return None
        seen[r] += call
        if call and turn_budget is not None and 0 < turn_budget[r] <= seen[r]:   # its last allowed turn was a tool call: over, nothing is run
            turn_out[r] = True
            return None
        pend = env.turn_end(probs[r // n], tok.decode(turn.tolist()), key=r)
        if pend is None:
            return None
        w = Waiting(pend, r, used)
        more = w.ready()                                         # a calculator's result is there at once; a shell's makes the slot wait
        return w if more is None else more
    return f


class Waiting:
    """A turn's tool results for the sampler: ready() -> None, or the tokens to feed."""
    def __init__(self, pend, r, used):
        self.pend, self.r, self.used = pend, r, used

    def ready(self):
        more = self.pend.ready()
        if more is None:
            return None
        self.used[self.r] += self.pend.n_ok                       # calls that worked (calc: evaluated; shell: exit code 0)
        return tok.encode(more)[(0 if tok.bos is None else 1):]


def rollouts(probs, n, temp, seed):
    """Sample and score: the sampler's arrays plus, per rollout, correct (the environment's reward), formatted (ended its
    turn with a \\boxed answer after closed reasoning), called (made a tool call), used (one that worked), turns;
    reward [problems, n] (a problem with must: (used + correct) / 2; else correct) and the environments' tool counts."""
    env.reset()
    N = len(probs) * n
    n_ok = np.zeros(N, np.int64)
    bud = np.repeat(np.array([(a.budgets or {}).get(p.get("effort"), [0, 0]) for p in probs], np.int64).reshape(-1, 2), n, 0)   # [N, (reasoning, turns)]
    turn_out = np.zeros(N, bool)
    R, stats = sampler.generate([p["ids"] for p in probs], n, a.max_new, stop, temp=temp, seed=seed, slots=a.slots, arrays=True,
                                turn_end=turn_end_for(probs, n, n_ok, bud[:, 1], turn_out), shrink=a.shrink, routes=bool(a.expert_replay),
                                on_done=env.close if env.tools else None, think=(THINK, THINK_END), budget=bud[:, 0])
    R["ended"] = R["ended"] & ~turn_out                            # (out of turns: counts as cut, reward 0)
    R["turn_out"], R["think_forced"] = turn_out, R["think_forced"] > 0
    sampler.free()
    env.collect()                                                  # (tasks: the checkers' scores, from the sandboxes)
    correct, formatted = np.zeros(N, np.float32), np.zeros(N, bool)
    closed = np.zeros(N, bool)
    ans_len = np.full(N, np.nan, np.float32)                       # tokens after </think> in the last turn of a rollout that ended (the answer)
    turns = np.ones(N, np.int64)
    for r in range(N):
        t = R["tokens"][r, :R["length"][r]]
        turns[r] += int((t == ASSISTANT).sum())
        t = t[last_turn(t):]
        w = np.nonzero(t == THINK_END)[0]
        closed[r] = len(w) > 0
        if len(w):                                               # only what follows </think> is read by the reward
            text = "</think>" + tok.decode(t[w[0] + 1:].tolist())
            correct[r] = env.reward(probs[r // n], text, bool(R["ended"][r]), r)
            formatted[r] = bool(R["ended"][r]) and env.formatted(probs[r // n], text)
            if R["ended"][r]:
                ans_len[r] = len(t) - w[0] - 1
        elif getattr(env.of(probs[r // n]), "every_turn", False):  # (chat: the turns answered right before this one count)
            correct[r] = env.reward(probs[r // n], "", False, r)
    must = np.repeat(np.array([bool(p.get("must")) for p in probs]), n)
    moded = np.repeat(np.array(["must" in p for p in probs]), n)   # problems of an environment with must-use / may-use modes
    used = n_ok > 0
    rew = np.where(must, (used + correct) / 2, correct).astype(np.float32)
    eff = np.repeat(np.array([p.get("effort") or "" for p in probs]), n)                       # each rollout's thinking effort
    pen = np.repeat(np.array([a.efforts.get(p.get("effort"), 0.0) for p in probs], np.float32), n)   # its cost per generated token
    gen = ((np.arange(a.max_new)[None, :] < R["length"][:, None]) & ~R["forced"]).sum(1)     # tokens the model generated
    R.update(eff=eff, gen=gen, reward0=rew.reshape(len(probs), n), ans_len=ans_len)
    rew = (rew - pen * gen).astype(np.float32)
    called = turns > 1
    for r in range(N):                                             # (chat: a user turn is not a tool call)
        e = env.of(probs[r // n])
        if getattr(e, "every_turn", False):
            called[r] = e.called(r)
    R.update(reward=rew.reshape(len(probs), n), correct=correct, formatted=formatted, closed=closed, turns=turns, called=called, used=used, must=must, moded=moded)
    R["tool"] = {name: e.counts() for name, e in env.envs.items() if e.tools}
    R["tool_eff"] = {name: {f_: {k[2:]: v for k, v in d.items()} for f_, d in e.by_eff.items()} for name, e in env.envs.items() if e.tools}
    return R, stats


def shares(R, sel=None):
    """Accuracy, accuracy among formatted answers, tool use by mode, of the rollouts sel (all)."""
    sel = np.ones(len(R["correct"]), bool) if sel is None else sel
    c, f, m = R["correct"][sel], R["formatted"][sel], R["must"][sel]
    out = dict(accuracy=float(c.mean()), formatted=float(f.mean()), accuracy_formatted=float(c[f].mean()) if f.any() else None)
    md = R["moded"][sel]
    if md.any():
        for name, s2 in (("must", m & md), ("may", ~m & md)):
            if s2.any():
                out.update({f"called_{name}": float(R["called"][sel][s2].mean()), f"used_{name}": float(R["used"][sel][s2].mean()),
                            f"accuracy_{name}": float(c[s2].mean()), f"reward_{name}": float(R["reward"].reshape(-1)[sel][s2].mean())})
    elif R["called"][sel].any():
        out.update(called=float(R["called"][sel].mean()), used=float(R["used"][sel].mean()))
    return out


def summary(R, pm, n, tool, by_effort=True):
    """The numbers of a step over the problems pm (bool per problem); tool: the tool counts that belong to them, or None."""
    sel = np.repeat(pm, n)
    rew = R["reward0"][pm]                                       # before the thinking penalty
    same = (rew == rew[:, :1]).all(1)
    L = R["length"][sel]
    live, after, ent = R["live"][sel], R["after"][sel], R["entropy"][sel]
    rec = dict(reward=float(rew.mean()), groups=int(pm.sum()), groups_all_right=int((same & (rew[:, 0] == 1)).sum()), groups_all_wrong=int((same & (rew[:, 0] == 0)).sum()),
               groups_zero_adv=int(same.sum()), groups_mixed=int((~same).sum()),
               entropy=float(ent[live].mean()), entropy_think=float(ent[live & ~after].mean()) if (live & ~after).any() else None,
               entropy_answer=float(ent[live & after].mean()) if (live & after).any() else None,
               logprob=float(R["logprob"][sel][live].mean()), length=float(L.mean()), length_median=float(np.median(L)),
               cut=float(1 - R["ended"][sel].mean()), no_think_end=float(1 - R["closed"][sel].mean()), tokens=int(L.sum()))
    rec.update(shares(R, sel), reward_trained=float(R["reward"][pm].mean()), generated=float(R["gen"][sel].mean()))
    rec["penalty"] = float((R["reward0"][pm] - R["reward"][pm]).mean())                     # (negative: a bonus)
    al = R["ans_len"][sel]
    rec.update(answer_tokens=float(np.nanmean(al)) if np.isfinite(al).any() else None,      # after </think>, last turn, rollouts that ended
               think_forced=float(R["think_forced"][sel].mean()), turn_out=float(R["turn_out"][sel].mean()),   # shares of rollouts: fed a </think>; out of turns
               think_tokens=float(((R["live"][sel] & ~R["after"][sel]).sum(1) / R["turns"][sel]).mean()))     # reasoning tokens per turn
    for name, cost in a.efforts.items() if by_effort else ():
        s2 = (R["eff"] == name) & sel
        if s2.any():
            rec[f"penalty_{name}"] = float(cost * R["gen"][s2].mean())                       # (negative: a bonus)
            f = R["formatted"][s2]
            rec.update({f"reward_{name}": float(R["reward0"].reshape(-1)[s2].mean()), f"accuracy_{name}": float(R["correct"][s2].mean()),
                        f"formatted_{name}": float(f.mean()), f"accuracy_formatted_{name}": float(R["correct"][s2][f].mean()) if f.any() else None,
                        f"length_{name}": float(R["length"][s2].mean()), f"generated_{name}": float(R["gen"][s2].mean()),
                        f"cut_{name}": float(1 - R["ended"][s2].mean()), f"tool_rollouts_{name}": float(R["called"][s2].mean())})
    if tool is not None:
        used = R["turns"][sel] > 1
        r1 = rew.reshape(-1)
        rec.update(tool_rollouts=float(used.mean()), tool_calls=tool["calls"], tool_ok=tool["ok"], tool_bad_json=tool["bad_json"],
                   tool_error=tool["error"], tool_timeout=tool["timeout"], tool_problems=float(used.reshape(-1, n).any(1).mean()),
                   reward_with_tool=float(r1[used].mean()) if used.any() else None,
                   reward_without_tool=float(r1[~used].mean()) if (~used).any() else None,
                   fed_tokens=int(R["forced"][sel].sum()), turns=float(R["turns"][sel].mean()))
    return rec


def cells(R, probs, n):
    """The step's numbers by environment x effort, with "mean" for all of a dimension: {env: {effort: summary}}."""
    pe = np.array([p["env"] for p in probs])
    pf = np.array([p.get("effort") or "" for p in probs])
    out = {}
    for E in list(NAMES) + ["mean"]:
        for F in list(a.efforts) + ["mean"]:
            pm = (np.ones(len(probs), bool) if E == "mean" else pe == E) & (np.ones(len(probs), bool) if F == "mean" else pf == F)
            if not pm.any():
                continue
            tl = None
            if R["tool"] and (E == "mean" or E in R["tool"]):
                by = [R["tool_eff"][e_] for e_ in (R["tool"] if E == "mean" else [E])]
                tl = {k: sum(v[k] for b in by for f_, v in b.items() if F == "mean" or f_ == F) for k in ("calls", "ok", "bad_json", "error", "timeout")}
            c = summary(R, pm, n, tl, by_effort=False)
            c["rollouts"] = int(pm.sum()) * n
            if "gap_roll" in R:
                gs, gn = R["gap_roll"]
                sel = np.repeat(pm, n)
                c["lp_gap"] = float(gs[sel].sum() / gn[sel].sum()) if gn[sel].sum() else None
            out.setdefault(E, {})[F] = c
    return out


def env_mask(probs, name):
    return np.array([p["env"] == name for p in probs])


def eval_rollouts(tp, n, temp, seed, chunk):
    """rollouts() over the test problems a chunk at a time; the per-rollout arrays evaluate() reads, joined."""
    parts = [rollouts(tp[i:i + chunk], n, temp, seed + i)[0] for i in range(0, len(tp), chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("correct", "formatted", "must", "moded", "called", "used", "reward", "ended", "length")}


def eval_numbers(Rg, Rs, pm):
    g, s2 = np.repeat(pm, 1), np.repeat(pm, a.eval_n)
    return dict(greedy=float(Rg["correct"][g].mean()), sampled=float(Rs["correct"][s2].mean()), greedy_shares=shares(Rg, g), sampled_shares=shares(Rs, s2),
                greedy_cut=float(1 - Rg["ended"][g].mean()), sampled_cut=float(1 - Rs["ended"][s2].mean()),
                greedy_len=float(Rg["length"][g].mean()), sampled_len=float(Rs["length"][s2].mean()), problems=int(pm.sum()))


def evaluate(step):
    """Every environment's test set: one near-greedy and --eval_n sampled rollouts per problem. The log's top-level
    greedy / sampled are the mean over the environments; "envs" has each one's numbers."""
    if not test:
        return
    t1 = time.perf_counter()
    def run(n, temp, seed):
        """All test problems in one call of the sampler if their prompts' states fit (few calls: a call takes at least
        max_new decode steps however few rollouts it has); half as many at a time after an out-of-memory error."""
        chunk = len(test)
        while True:
            try:
                model.free(); sampler.free(); gc.collect(); torch.cuda.empty_cache()
                print(f"  eval: {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB held before sampling, {chunk} problems x {n} at a time", flush=True)
                return eval_rollouts(test, n, temp, seed, chunk)
            except torch.OutOfMemoryError:
                if chunk <= 32:
                    raise
                chunk = (chunk + 1) // 2

    Rg = run(1, 1e-3, 10 ** 6 + step)
    Rs = run(a.eval_n, a.temp, 2 * 10 ** 6 + step)
    rec = dict(kind="eval", step=step, **eval_numbers(Rg, Rs, np.ones(len(test), bool)), envs={})
    for name, e in env.envs.items():
        pm = env_mask(test, name)
        er = rec["envs"][name] = eval_numbers(Rg, Rs, pm)
        sub = [p for p in test if p["env"] == name]
        for kind, R_ in (("greedy", Rg), ("sampled", Rs)):
            er.update({f"{kind}_{k}": v for k, v in e.after_step(sub, R_["reward"][pm], update=False).items()})
    for k in ("greedy", "sampled", "greedy_cut", "sampled_cut"):
        rec[k] = float(np.mean([rec["envs"][name][k] for name in NAMES]))
    rec["seconds"] = time.perf_counter() - t1
    write(rec)
    if os.path.exists(ad_path) and step:
        import shutil
        shutil.copy(ad_path, os.path.join(a.out, f"adapter_step{step}.pt"))
    print(f"  eval at step {step}: " + "; ".join(f"{name}-{rec['envs'][name]['problems']} near-greedy {100 * rec['envs'][name]['greedy']:.1f}%, sampled "
          f"{100 * rec['envs'][name]['sampled']:.1f}% (cut {100 * rec['envs'][name]['greedy_cut']:.1f}% / {100 * rec['envs'][name]['sampled_cut']:.1f}%)" for name in NAMES)
          + f"; mean {100 * rec['greedy']:.1f}% / {100 * rec['sampled']:.1f}%; {rec['seconds']:.0f} s", flush=True)


def train_pass(probs, R, adv, lr):
    """--passes optimizer steps on the step's rollouts. Returns stats.

    Pass 1 is REINFORCE: the gradient of -sum(advantage * log p(token)) / (generated tokens of the step), one Adam step,
    adapters merged. It also keeps the trainer's log-probability of every trained token under the weights the rollouts
    were sampled from. Every further pass is a PPO-clip step on the same rollouts with the weights of the pass before:
    ratio = p_now(token) / p_then(token), per token; the token's weight is advantage * ratio, or 0 where the ratio has
    already left [1 - clip, 1 + clip] in the direction the advantage pushes (above for a positive advantage, below for
    a negative one). The ratios are found in the pass's own forward: no extra forward."""
    n, M = a.n, a.max_new
    Lg = R["length"]
    n_gen = int(Lg.sum())
    docs = []
    for r in (np.arange(adv.size) if a.gap_dump else np.nonzero(adv.reshape(-1) != 0)[0]):
        ids = probs[r // n]["ids"]
        L = int(Lg[r])
        gen = ~R["forced"][r, :L]
        t = np.concatenate([np.asarray(ids), R["tokens"][r, :L]])
        w = np.concatenate([np.zeros(len(ids), np.float32), np.where(gen, adv.reshape(-1)[r], 0).astype(np.float32)])
        ref = np.concatenate([np.full(len(ids), -1), r * M + np.arange(L)])       # (fed tokens too: for their experts; not trained on, see sel)
        docs.append((t, w, ref))
    batches = list(pack(docs, a.row_tokens, a.rows))
    lp_s = torch.from_numpy(R["logprob"].reshape(-1)).to(dev)
    fed = torch.from_numpy(R["forced"].reshape(-1)).to(dev)
    rts, rok = (R["routes"].reshape(len(Lg) * M, *R["routes"].shape[2:]), R["route_ok"].reshape(-1)) if a.expert_replay else (None, None)
    model.route_stat = None
    old = torch.zeros(len(Lg) * M, device=dev)                     # the trainer's log-probabilities at pass 1
    gap_sum, gap_max, gap_n, sgn, n_tok = 0.0, 0.0, 0, 0.0, 0
    g_s, g_n = torch.zeros(len(Lg), device=dev), torch.zeros(len(Lg), device=dev)   # per rollout: sum of |gap|, tokens
    out = dict(train_docs=len(docs), micro_batches=len(batches), gen_tokens=n_gen, passes=a.passes)
    for k in range(a.passes):
        model.zero_grad()
        cs = dict(n=0, off=0, kl=0.0, dev=0.0)
        if a.expert_replay and k == 0:
            model.route_stat = [0, 0, 0]
        for tk, tg, w, ref, rs in batches:
            model.docs = docs_info(rs, a.row_tokens, dev)
            rf = torch.from_numpy(ref).to(dev)
            sel = (rf >= 0) & ~fed[rf.clamp(min=0)]                   # the generated tokens
            if a.expert_replay:
                okn = ref >= 0
                okn[okn] = rok[ref[okn]]
                model.replay = (torch.from_numpy(rts[ref[okn]]).to(dev), torch.from_numpy(okn).to(dev))
            wt = torch.from_numpy(w).to(dev)

            def clipped(nll):
                lr_ = torch.zeros_like(nll)
                lr_[sel] = -nll[sel] - old[rf[sel]]                  # log ratio
                ratio = lr_.exp()
                off = ((wt > 0) & (ratio > 1 + a.clip)) | ((wt < 0) & (ratio < 1 - a.clip))
                tr = sel & (wt != 0)
                cs["n"] += int(tr.sum()); cs["off"] += int((off & tr).sum()); cs["kl"] += float(-lr_[tr].sum()); cs["dev"] += float(lr_[tr].abs().sum())
                return torch.where(off, torch.zeros_like(wt), wt * ratio)

            nll = model.weighted(torch.from_numpy(tk).to(dev), torch.from_numpy(tg).to(dev), wt if k == 0 else clipped, 1.0 / n_gen)
            model.docs = None
            model.replay = None
            if k == 0:
                old[rf[sel]] = -nll[sel]
                d = -nll[sel] - lp_s[rf[sel]] if a.temp == 1.0 else torch.zeros(1, device=dev)
                if a.temp == 1.0:
                    g_s.index_add_(0, rf[sel] // M, d.abs()); g_n.index_add_(0, rf[sel] // M, torch.ones_like(d))
                gap_sum += float(d.abs().sum()); gap_max = max(gap_max, float(d.abs().max())); gap_n += int(sel.sum()); sgn += float(d.sum())
                n_tok += tk.size
        if k == 0 and model.route_stat:
            rs_ = model.route_stat                                   # how often the trainer alone would have chosen other experts than the sampler
            out.update(route_differ=rs_[0] / max(rs_[2], 1), route_swapped=rs_[1] / max(rs_[2], 1))
            print(f"   expert replay: the trainer's own choice differed on {100 * out['route_differ']:.2f}% of (token, expert pass), {out['route_swapped']:.4f} experts each on average", flush=True)
            model.route_stat = None
        if k == 0:
            R["gap_roll"] = (g_s.cpu().numpy(), g_n.cpu().numpy())
            if a.gap_dump:
                row_col = np.full(len(Lg), -1, np.int64)             # the column of each rollout's first generated token in its training row
                for b_ in batches:
                    rf_ = b_[3].reshape(-1, a.row_tokens)
                    jj, cc = np.nonzero(rf_ >= 0)
                    rr_ = rf_[jj, cc] // M
                    first = np.full(len(Lg), a.row_tokens, np.int64)
                    np.minimum.at(first, rr_, cc - rf_[jj, cc] % M)  # (column of the rollout's token 0)
                    row_col[first < a.row_tokens] = first[first < a.row_tokens]
                np.savez_compressed(a.gap_dump, tokens=R["tokens"], length=Lg, forced=R["forced"], lp_sampler=R["logprob"], lp_trainer=old.reshape(len(Lg), M).cpu().numpy(),
                                    entropy=R["entropy"], prompt_len=np.array([len(p["ids"]) for p in probs]), env=np.array([p["env"] for p in probs]),
                                    effort=np.array([p.get("effort") or "" for p in probs]), reward=R["reward0"], n=n,
                                    row_col=row_col, adv=adv)
                print("gap dump written:", a.gap_dump, "mean |gap|", gap_sum / max(gap_n, 1), flush=True)
                model.free(); sampler.refresh()
                sys.exit(0)
            if a.max_lp_gap and gap_sum / max(gap_n, 1) > a.max_lp_gap:    # the trainer no longer scores what the sampler sampled: its gradient is not trusted
                out["skipped_update"] = 1
                print(f"   NO UPDATE: sampler vs trainer gap {gap_sum / max(gap_n, 1):.3f} is above --max_lp_gap {a.max_lp_gap}", flush=True)
                changed, differ = 0, 0
                ga, gb = lora.grads(model.acc)
                out["grad_norm"] = float((ga.square().sum() + gb.square().sum()).sqrt())
                break
        ga, gb = lora.grads(model.acc)
        gnorm = float((ga.square().sum() + gb.square().sum()).sqrt())
        if k == 0: out["grad_norm"] = gnorm                        # (before clipping)
        if a.grad_clip and gnorm > a.grad_clip:
            ga, gb = ga * (a.grad_clip / gnorm), gb * (a.grad_clip / gnorm)
            out["grad_clipped"] = 1
        if not os.environ.get("RL_NO_STEP"):                       # (a check: without the update every ratio must be 1)
            lora.step(ga, gb, lr)
        changed, differ = lora.merge()
        if k:
            out[f"clipped_{k + 1}"] = cs["off"] / max(cs["n"], 1)    # share of trained tokens with no gradient in pass k + 1
            out[f"kl_{k + 1}"] = cs["kl"] / max(cs["n"], 1)          # mean log(p_then / p_now) over them, before that pass's step
            out[f"ratio_dev_{k + 1}"] = cs["dev"] / max(cs["n"], 1)  # mean |log ratio|
    model.free()
    sampler.refresh()
    out.update(train_tokens=n_tok, lp_gap=gap_sum / max(gap_n, 1), lp_gap_max=gap_max, lp_gap_signed=sgn / max(gap_n, 1),
               grad_a=float(ga.norm()), grad_b=float(gb.norm()), bf16_changed=changed, bf16_differ=differ)
    return out


if a.eval_only:
    evaluate(step0)
    sys.exit(0)
if step0 % max(a.eval_every, 1) == 0 and a.eval_every and not any(r.get("kind") == "eval" and r["step"] == step0 for r in done_recs):
    evaluate(step0)
for step in range(step0, a.steps):
    t1 = time.perf_counter()
    probs = [tokens(p) for p in env.train_problems(step, a.prompts, a.seed)]
    if step == step0:                                              # the prompt files (prompts/) as this run reads them
        from rl import prompts
        json.dump(prompts.used(), open(os.path.join(a.out, "prompts.json"), "w"), indent=1)
    R, stats = rollouts(probs, a.n, a.temp, a.seed * 100003 + step)
    t2 = time.perf_counter()
    rew, rew0 = R["reward"], R["reward0"]
    same = (rew0 == rew0[:, :1]).all(1)                          # zero-advantage groups: by the reward before the thinking penalty
    adv = rew - rew.mean(1, keepdims=True)
    adv[same] = 0
    L = R["length"]
    M = a.max_new
    R["live"] = (np.arange(M)[None, :] < L[:, None]) & ~R["forced"]
    after = np.cumsum(R["tokens"] == THINK_END, 1) - np.cumsum(R["tokens"] == THINK, 1) > 0     # from a </think> to the next <think>
    R["after"] = np.concatenate([np.zeros((len(L), 1), bool), after[:, :-1]], 1)     # the tokens sampled after </think>
    tool_all = {k: sum(t[k] for t in R["tool"].values()) for k in ("calls", "ok", "bad_json", "error", "timeout")} if R["tool"] else None
    rec = dict(kind="step", step=step + 1, **summary(R, np.ones(len(probs), bool), a.n, tool_all),
               sample_s=t2 - t1, sample_tok_s=float(L.sum() / stats["decode_s"]), sample_steps=stats["steps"],
               sample_mem_gb=stats["mem_gb"], park_steps=stats.get("park_steps", 0), row_steps=stats["row_steps"], lr=a.lr * min(1.0, (step + 1) / max(a.warmup, 1)), envs={})
    for name, e in env.envs.items():
        pm = env_mask(probs, name)
        rec["envs"][name] = summary(R, pm, a.n, R["tool"].get(name))
        rec["envs"][name].update(e.after_step([p for p in probs if p["env"] == name], rew0[pm]))
    if a.keep_rollouts and step % a.keep_rollouts == 0:
        with open(os.path.join(a.out, f"rollouts_step{step + 1}.jsonl"), "w") as f:
            for name in NAMES:
                for g in np.nonzero(env_mask(probs, name))[0][[0, 1, -2, -1]]:     # (calc: two must-use and two may-use problems)
                    for r in range(g * a.n, (g + 1) * a.n):
                        p = probs[g]
                        f.write(json.dumps(dict(env=name, problem=p["problem"], gold=p["answer"], reward=float(rew0.reshape(-1)[r]), must=p.get("must"),
                                                effort=p.get("effort"), reward_trained=float(rew.reshape(-1)[r]), generated=int(R["gen"][r]),
                                                **({"family": p["family"], "level": p["level"]} if "family" in p else {}),
                                                ended=bool(R["ended"][r]), text=tok.decode(R["tokens"][r, :L[r]].tolist()))) + "\n")
    if not a.no_train and ((~same).any() or a.gap_dump):
        torch.cuda.reset_peak_memory_stats()
        rec.update(train_pass(probs, R, adv, rec["lr"]))
        rec.update(norm_a=float(lora.a.norm()), norm_b=float(lora.b.norm()),
                   delta_rms=float(lora.alpha * (lora.b @ lora.a).pow(2).sum((1, 2)).mean().sqrt() / cfg.d_model),
                   train_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   skipped_tokens=float(L[np.repeat(same, a.n)].sum() / L.sum()))
        torch.save(dict(lora=lora.state(), step=step + 1, config=config_json, args=vars(a)), ad_path + ".tmp")
        os.replace(ad_path + ".tmp", ad_path)
        if a.save_every and (step + 1) % a.save_every == 0:
            import shutil
            shutil.copy(ad_path, os.path.join(a.out, f"adapter_step{step + 1}.pt"))
    rec["cells"] = cells(R, probs, a.n)                            # every number by environment x effort (the page's selectors)
    rec["train_s"] = time.perf_counter() - t2
    # MFU as pretraining counts it (scripts/train.py): flop_params per token, 2x forward (sampling), 6x forward + backward
    # (a training pass), over the GPU's dense bf16 peak. mfu = both over the whole step's time.
    fl = (2 * N_ACT * int(L.sum()), 6 * N_ACT * rec.get("train_tokens", 0) * a.passes)
    rec.update(mfu_sample=fl[0] / (PEAK * max(stats["decode_s"], 1e-9)), mfu_train=fl[1] / (PEAK * max(rec["train_s"], 1e-9)),
               mfu=(fl[0] + fl[1]) / (PEAK * (time.perf_counter() - t1)), gpu=torch.cuda.get_device_name(0))
    rec["step_s"] = time.perf_counter() - t1
    write(rec)
    print(f"step {step + 1}: reward {rec['reward']:.3f}; groups all right {rec['groups_all_right']}, all wrong {rec['groups_all_wrong']}, mixed {rec['groups_mixed']}; "
          f"entropy {rec['entropy']:.3f} (think {rec['entropy_think'] or 0:.3f}, answer {rec['entropy_answer'] or 0:.3f}); length {rec['length']:.0f}, "
          f"cut {100 * rec['cut']:.1f}% (out of turns {100 * rec['turn_out']:.1f}%), reasoning closed for it {100 * rec['think_forced']:.1f}%, "
          f"reasoning {rec['think_tokens']:.0f} tokens a turn, answer {rec['answer_tokens'] or 0:.0f} tokens; lp gap {rec.get('lp_gap', 0):.4f}; |b| {rec.get('norm_b', 0):.4f}, bf16 changed {rec.get('bf16_changed', 0)}; "
          f"sample {rec['sample_s']:.0f} s ({rec['sample_tok_s']:.0f} tok/s, {stats['steps']} steps, {stats['compactions']} compactions, peak {stats['mem_gb']:.0f} GB, "
          f"waiting slots {100 * rec['park_steps'] / max(rec['row_steps'], 1):.2f}%), train {rec['train_s']:.0f} s ({rec.get('train_tokens', 0)} tokens); MFU {100 * rec['mfu']:.1f}% (sampling {100 * rec['mfu_sample']:.1f}%, training {100 * rec['mfu_train']:.1f}%)"
          + "".join(f"; pass {k}: {100 * rec[f'clipped_{k}']:.1f}% of tokens clipped, mean |log ratio| {rec[f'ratio_dev_{k}']:.4f}, KL {rec[f'kl_{k}']:.5f}" for k in range(2, a.passes + 1) if f"clipped_{k}" in rec), flush=True)
    if any(f"reward_{e_}" in rec for e_ in a.efforts):
        print("   effort " + "; ".join(f"{e_}: reward {rec[f'reward_{e_}']:.3f}, generated {rec[f'generated_{e_}']:.0f} tokens (penalty {rec[f'penalty_{e_}']:+.3f}), "
                                         f"cut {100 * rec[f'cut_{e_}']:.1f}%" for e_ in a.efforts if f"reward_{e_}" in rec), flush=True)
    for name in NAMES:
        e = rec["envs"][name]
        line = (f"   {name}: reward {e['reward']:.3f}, accuracy {e['accuracy']:.3f}, formatted {100 * e['formatted']:.1f}% (accuracy among them {e['accuracy_formatted'] or 0:.3f}), "
                f"mixed groups {e['groups_mixed']}/{e['groups']}, length {e['length']:.0f}, cut {100 * e['cut']:.1f}%")
        if "tool_calls" in e:
            line += (f"; tool: {100 * e['tool_rollouts']:.1f}% of rollouts call it, {e['tool_calls']} calls: {e['tool_ok']} worked, {e['tool_error']} failed, "
                     f"{e['tool_bad_json']} malformed, {e['tool_timeout']} timed out; {100 * e['fed_tokens'] / max(e['tokens'], 1):.1f}% fed tokens")
        if "called_must" in e:
            line += (f"; must-use half: called {100 * e['called_must']:.1f}%, accuracy {e['accuracy_must']:.3f}; may-use half: called {100 * e['called_may']:.1f}%, "
                     f"accuracy {e['accuracy_may']:.3f}")
        line += "".join(f"; {e_}: reward {e[f'reward_{e_}']:.3f}, {e[f'generated_{e_}']:.0f} tokens" for e_ in a.efforts if f"reward_{e_}" in e)
        if "levels" in e:
            line += "; " + ", ".join(f"{f} L{lv} {e['family_reward'].get(f, 0):.2f}" for f, lv in e["levels"].items())
        print(line, flush=True)
    if a.profile and model.prof:
        tot = sum(model.prof.values())
        print("   " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(model.prof.items(), key=lambda kv: -kv[1])[:14]) + f"; total {tot:.1f} s", flush=True)
        model.prof.clear()
    if a.eval_every and ((step + 1) % a.eval_every == 0 or step + 1 == a.steps):
        evaluate(step + 1)
print("done", flush=True)
