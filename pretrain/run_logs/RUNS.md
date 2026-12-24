# Where the hyperparameters come from: the runs, by question

This folder holds the record of every pretraining and SFT run of `pretrain/` (23 Nov to 24 Dec 2026), so that each
setting of the December run can be traced to the runs or the reasoning behind it.

- **This file**: the questions that were asked, the runs that answered them, what came out, and what was decided.
  The table at the end maps each hyperparameter of the December run to its origin.
- **`RUNS_TABLE.md`** / **`runs.json`**: every run (315) with its date, name, settings, steps, final training loss,
  held-out loss and MFU, grouped like the sections below. Both are generated from the logs by
  `scripts/make_runs_index.py`.
- **The logs**: `results/` and `logs/` hold the compressed copies (`.xz`) of the folders of the same names in
  `pretrain/`. `scripts/pack_logs.py unpack <dir>` restores them byte for byte, and `SHA256SUMS` lists the
  originals. More under "The files" at the end.
- **`../docs/mfu/`**: the Codex agent's MFU study of the 20-layer model (the source of the December run's speed
  settings), described under question 22.

How to read the numbers:
- The **held-out** number is the headline bits per byte of the last evaluation. The held-out sets changed with the
  corpus, so numbers only compare within one corpus, and usually within one section.
- **One seed per setting.** Runs of one config differ by up to 0.01 (five identical KDA runs, 27 Nov: 1.0458 to
  1.0546). A difference below that from a single pair is weak evidence, and the decisions below were often made on
  such pairs. Where that is so, it says so.
- **`lr`** in a config is the rate for 5,200 steps of 64 rows. A run uses
  `lr * (total_steps / 5200) ** steps_horizon * (batch_seqs / 64) ** batch_horizon` (question 4, question 7). The
  rows of 8,192 tokens since 7 Dec are counted as two rows of 4,096, which is where `lr=0.0026390` = 2e-3 x 2^0.4
  comes from.
- The model changed many times. "Main config" means the model and settings of that day. `README.md` describes the
  model as it is now.

## 1. Codex-era baselines on comma_1b (23-24 Nov)

The first MoE runs of the 23 Nov spec: 12 layers, d 768, 256 experts of 384 (top 8), GQA with 3 key/value heads, init_std 0.02, on the 945M-token corpus `comma_1b`, 64 rows of 2,048 per step, about 1,600 steps. The lr pairs
`q14_lr0p33` / `q14_lr1` / `q14_lr3` (2e-4, 6e-4, 1.8e-3) gave 1.054 / 0.962 / 0.944: the highest rate was best.
`half14` tested two micro-batches; `m1124_114449` dropped GQA (0.975). These are the starting point only: the model
was replaced the same day.

## 2. The main config of 24 Nov: lr and per-module knobs

The model got 128 experts (the spec had 256) with one always on, and a unit-RMS input embedding
(`m1124_145556`, "Main config", 0.911). These runs had a time budget, not a fixed length: about 1,800 steps for
the first six and 2,600 steps for the "20 min" ones, so compare within those sets. One setting varied at a time:
- lr 1e-3 / 2e-3 / 4e-3: 0.930 / **0.911** / 0.922, so 2e-3 stayed.
- Embedding knob x0.3 / x3 / x9: 0.920 / 0.919 / 0.915, all worse than x1.
- AttnRes knob x0.3 / x1 / x3: 0.873 / **0.870** / 0.890, so x1 stayed.
- MLP (expert) knob x0.5 / x2: 0.903 / **0.867**.
- Bias knob x5: 0.874.
- MLP x2 + bias x5: **0.862**, adopted.
- MLP x4 + bias x5: 0.876.
- With MLP x2 + bias x5, lr 1.4e-3 / 2.8e-3 gave 0.864 / 0.866, and router knob x0.3 / x3 gave 0.868 / 0.870:
  neither changed.
- Repeat check: the main config with seed 1, run twice, ended at 0.902 and 0.877 (seed 0: 0.870). The
  difference between runs at this length is up to 0.03, larger than most of the knob effects above.

**Decided:** `lr_mlp_knob` 2, `lr_bias_knob` 5 (both later replaced, question 11).

## 3. Architecture switches of 24 Nov

At 20 minutes. QK-norm with a learned per-head scale (`m1124_203639`) gave 0.8438, against 0.862 for the best
run of question 2. Against it:
- norm gains fixed at 1: 0.857, so the gains stay learned (`norm_gain`);
- lr 4e-3: 0.845;
- key-side value gate: 0.844;
- NorMuon + Polar Express: 0.846;
- ReLU² experts: 0.849;
- plain sigmoid expert gates (no renormalisation over the selected experts): 0.862, so `gate_norm` stays.

**Decided:** QK-norm replaced QK-clip, with `qk_scale_init` 2 (not swept). The value gate was kept, and with the
query-side gate it paid off later (question 9). SwiGLU experts, renormalised gates, learned norm gains and plain
Muon all stayed. The user's notes list ReLU² as "might work in future".

## 4. lr against run length (`steps_horizon`, 25 Nov)

These were pairs of runs at 2.5, 5, 10, 20, 40, 80 and 160 minutes (288 to 20,970 steps), each pair at two rates
(group 4 in RUNS_TABLE.md). The best lr fell from about 3e-3 at 10 minutes to about 0.9e-3 at 160 minutes. A free
fit gives an exponent of -0.45, and fits through lr 2e-3 at 20 minutes give -0.37 to -0.44.

**Decided:** `steps_horizon` -0.4, with `lr` given for `steps_ref` 5,200 steps. It still applies in the December
run: its rate is computed over the 42,574 steps of main + cooldown.

## 5. Weight decay (25 Nov, one epoch)

At 40 minutes (5,212 steps, one pass), wd 0.03 / **0.1** / 0.3 / 1.0 gave 0.786 / **0.783** / 0.788 / 0.814.

**Decided:** 0.1, until the multi-epoch test of 7 Dec (question 20) changed it to 0.3.

## 6. Corpus, embedding tables, AttnRes, GQA, init, eps (25 Nov)

All on the Nemotron-CC web corpus, 2,540 steps:
- Several embedding tables (2 to 8): 1.011 to 1.039, all worse than one (1.001). Dropped.
- AttnRes knob 0.03 to 9 (the runs named "no Dg"): 0.994 to 1.090, best at 1.0, which stayed.
- GQA (3 key/value heads) baseline: 1.0054.
  - lr x2 / x0.5: 1.0102 / 1.0149.
  - 3 Newton-Schulz steps instead of 5: 1.0331, so `ns_steps` stays 5.
- init std x0.3 (0.006): 1.0018, better, adopted. x3: 1.0393.
- adam eps x0.1: 1.0079 and norm eps x0.1: 1.0103, both slightly worse, so neither changed.
- A tokenizer fitted to the corpus (`m1125_172854`) changed the held-out bytes, so its number is not comparable.

**Decided:** GQA with 3 key/value heads became standard again from 25 Nov 16:30 (attention had been plain
multi-head since 24 Nov 11:40; the user's notes list GQA under "worked"). Without it, a run a few hours earlier
had 1.001: no loss gain is recorded for it. One embedding table. `init_std` 0.006 (later replaced, question 11).
`adam_eps` stays 1e-8.

## 7. Batch size (`batch_horizon`, 25 Nov)

These were runs of 2 to 512 rows per step, two rates each, 2,540 steps (the table is in README.md, "lr, run length
and batch size"). From 64 to 512 rows the best lr grows with the batch size to the power 0.39 (±0.16). From 2 to 32
rows it stays flat between 6e-4 and 8e-4.

**Decided** on 27 Nov (the user: "look at the optimal batch size results and set horizon batch coefficient"):
`batch_horizon` 0.4, for scaling up from 64 rows. It sets the December run's peak: 128 rows of 8,192 count as
256 rows of 4,096, giving a factor of 4^0.4 = 1.74.

## 8. Long runs at 512 rows (25-26 Nov)

A 6,000-step run at 512 rows on Modal (`m1125_222458`, 0.823) was continued from step 3,600 to 18,600 steps
(`m1126_001245`, 0.783). `m1126_071130` and `m1126_091345` were attempts to run its last 4,200 steps on Olivia
after Modal reached its spend limit. These runs showed the length rule at
scale. No setting was chosen from them.

## 9. mix_v1: lr, bigram, Engram, unembedding lr, cool-down shape, value gates (26 Nov)

The corpus changed to web + LessWrong + Scott + SFT conversations with a 32k tokenizer and rows of 1,664. All runs
are 2,000 steps:
- lr 0.75e-3 / 1.5e-3 / **3e-3** / 6e-3: 1.0877 / 1.0778 / **1.0646** / 1.0689. 3e-3 became the main config.
- Bigram table (`m1126_180046`): ahead for 300 steps, then 1 to 3% behind. Dropped.
- DeepSeek Engram: 1.0751, against 1.0646 without it. Dropped.
- Unembedding lr x0.1 / x0.3 / x1 / x3 / x9: 1.067 / 1.061 / 1.064 / 1.062 / 1.069. That is flat within noise, so
  `lr_unemb_knob` stays 1 (the user's notes: "add unemb lr knob with muP" did not work).
- 1 - sqrt(t) cool-down over the last 20% at three rates: 1.0736 to 1.0745, against 1.0637 for the linear
  cool-down over 40%. Dropped: the schedule stays linear.
- Query-side value gate alone 1.0635; key-side alone 1.0637; both **1.0605**. Both became standard (27 Nov).

## 10. KDA layers (27 Nov)

Kimi Delta Attention in 3 of every 4 layers. All runs are 2,000 steps at lr 3e-3; the full table is in README.md,
"KDA layers":
- KDA 3:1: 1.046 to 1.055 over five runs of one config. Attention in every layer: 1.0605.
- `lr_kda_knob` 0.5 / 0.71 / 1.41 / 2: 1.069 / 1.060 / 1.059 / 1.051, none better than 1.
- `kda_head_dim` 32 (24 heads of 32): 1.068, worse than 12 heads of 64 (1.050).
- `kda_floor` -2.5: 1.0555.
- Decays that start 2x as fast: 1.058.
- The 4x and 8x runs, and the first runs at knob 1.41 and 2, lost layers to a 0/0 in the backward. It was fixed,
  and these runs are void.

**Decided** (the user: "make KDA canon"): `kda_ratio` 3, `lr_kda_knob` 1, `kda_floor` -5. `kda_conv` 4 is Kimi's
value, not swept.

## 11. The Codex agent's 1,000-step sweeps (27 Nov): lr, init, embedding, knobs, norm eps

A Codex agent ran a sweep of one setting at a time on the 12-layer KDA model: 1,000 steps of 64 rows of 1,664 on
mix_v1, 105 runs on birget and Olivia (the "1k ..." runs in RUNS_TABLE.md). The best value it found for each
setting was carried into the next sweep. The values in the configs of its later runs show what it carried:
lr 1.2596e-3, `init_std` 0.010794, `emb_std` 0.1333, `lr_attnres_knob` 0.5262, `lr_mlp_knob` 1.1440,
`lr_router_knob` 0.6714, `lr_bias_knob` 2.0831.

Each sweep's best run, from the logs (held-out bits per byte at step 1,000):

| setting | values tried | best run | its value |
|---|---|---|---|
| lr | 4e-4 to 2e-2 (12) | 1.1392 | 3e-3 (1e-3 to 2e-3 within 0.005) |
| init_std | 8e-4 to 0.04 (12) | 1.1377 | 0.02 and 0.028 (0.008 to 0.01 within 0.003) |
| emb_std | 0.133 to 6.67 (12) | 1.1347 | 0.133, the smallest tried |
| lr_attnres_knob | 0.133 to 6.67 (12) | 1.1382 | 1.0 |
| lr_mlp_knob (Olivia) | 0.4 to 2 (5) | 1.1383 | 1.33 (1.0: 1.1393) |
| lr_router_knob | 0.2 to 4.67 (10) | 1.1384 | 1.0 and 1.33 (0.5 to 0.67 within 0.001) |
| lr_bias_knob | 1 to 23.3 (10) | 1.1379 | 2.5 (all within 0.0013) |
| lr_emb_knob | 0.2 to 4.67 (10) | 1.1324 | 4.67, the largest tried |
| norm_eps | 2e-7 to 4.67e-6 (10) | 1.1294 | 3.3e-7 |

At 21:29 on 27 Nov the agent wrote rounded values into `configs/main.json`: lr 1.25e-3, `init_std` 0.01, `emb_std`
0.1, `norm_eps` 3e-7, `lr_mlp_knob` 1.0, `lr_router_knob` 0.6, `lr_emb_knob` 5.0, `lr_attnres_knob` 0.5,
`lr_bias_knob` 2.0. The user then said "use the new lr". The run with these values is "Tuned main" (`m1127_212942`,
1.0403 at 2,000 steps).

**Not recorded:** how the agent got from its sweeps to the carried values. They are not the argmins in the table
above (e.g. router 0.67 where the argmin is 1.0 to 1.33, and attnres 0.53 where it is 1.0), and the non-round
numbers suggest a curve fit. Its notes and its working folder were deleted (5 Dec, the user approved). The
carried and rounded values, and the sweep data above, are all that is left. Four of these settings are still the
December run's values: `lr_router_knob`, `lr_emb_knob`, `lr_attnres_knob` and `lr_bias_knob`, and so are `init_std`
0.01, `emb_std` 0.1 and `norm_eps` 3e-7. None of them was swept again on the later models.

## 12. bs 512, 20,000 steps (27 Nov)

`m1127_113642`: the tuned model at 512 rows on 4 GH200, 20,000 steps, 0.793. This was a long run of the day's
model, not a sweep. Its checkpoint was deleted on 6 Dec.

## 13. Embedding norm, value-gate optimizer, Polar Express / NorMuon (27-28 Nov)

- Unit-gain RMSNorm on the input embedding, without weight decay on it: 1.0403 -> **1.0320** (`m1127_213821`).
  Adopted ("Worked" in the user's notes).
- Adam for both value gates at gate knob 0.1 / 0.3 / **1** / 3 / 9: 1.0320 / 1.0295 / **1.0293** / 1.0334 / 1.0358.
  Adopted: Adam with `lr_attn_gate_knob` 1.0.
- Polar Express with plain Muon: 1.0312. Polar Express + NorMuon over MLP knob {0.65, 1, 1.5} x momentum
  {0.9, 0.95} x beta2 {0.9, 0.95, 0.99}: 1.0301 to 1.0367, none better than the baseline. Plain Muon with
  momentum 0.95 stays (the user's notes: no meaningful gain).

## 14. mix_v2: lr and AttnRes granularity (28 Nov)

The corpus changed to Ultra-FineWeb long documents + gpt-oss traces + LessWrong/Scott, with rows of 4,096. All
runs are 2,000 steps of 64 rows:
- lr 0.625e-3 / 1.25e-3 / 2.5e-3 / 3e-3: 0.9444 / 0.9274 / 0.9231 / **0.9244**. The user set 3e-3, then 2e-3 for
  the 16-layer model.
- AttnRes twice as fine (`block_sublayers` 2) at 3e-3: 0.9274, and 11% slower. Not adopted (the user: "it didn't
  work").

## 15. 16 layers and the SwiGLU bug (28-29 Nov)

All 16-layer runs before 29 Nov 13:00 diverged at step ~130. These were `m1128_221556`, `m1128_223807`, the
attnres_norm run `m1129_090847`, and the router lr / AttnRes lr / bias rate runs `m1129_11xxxx`. The cause was a
bug in the SwiGLU kernels at expert width 512, not a hyperparameter, so the results of these runs are void. After
the fix, `m1129_120431` (16 layers, lr 2e-3) reached 0.9013.

## 16. The new main model: 256 experts of d/4, heads of 128 (29 Nov)

This is the user's `architecture.md`: n_layer 16, d 1,024, 256 experts of 256, attention and KDA heads of 128.
- `m1129_134206`, lr 2e-3: **0.9013**. That equals the old 16-layer model with 172M instead of 268M active
  parameters.
- lr 3e-3: 0.9034. lr 1.4e-3: 0.9019. lr 2e-3 stays.
- `bias_rate` 3e-3 (`m1129_155828`): **0.9003**. Layer 0's routing improved from 11-16x to 5x the mean load.
- `lr_mlp_knob` 0.5 (`m1129_155829`): **0.9003**, with layer 0 balanced (1.3x).

**Decided** (the user: "set those recommendations to be default"): `lr_mlp_knob` 0.5 in the config. `bias_rate`
3e-3 was given on the launch line of every later run. Both gains are 0.001, within seed noise. They were taken for
the routing balance as much as for the loss. The combination of the two, and a second seed, were not run.

## 17. The loop (29 Nov)

The user: "3x loops of the middle half of layers", hardcoded. The main_v2 model without the loop reached 0.9003.
- With the loop (`m1129_191222`): **0.8868**, i.e. -0.0136 at the same tokens for twice the compute.
- With `block_sublayers` 8: 0.8868, and 6% faster.
- With `block_sublayers` 8 and `lr_mlp_knob` 0.5 on 2 GPUs: 0.8867, with layer 0 at 1.3x.

**Decided** (the user: "yes make default"): `loops` 3, `block_sublayers` 8. Never run: a run without the loop at
equal compute (4,000 steps).

## 18. The 10-hour run (30 Nov)

`m1130_005049`: the looped model, 20,000 steps of 128 rows, lr 2e-3 by the rule (1.54e-3 effective), bias_rate
3e-3, 4 GH200, sharded optimizer. Held-out 0.686 on mix_v2. It was the base of SFT v1-v5. Speed settings:
recompute and sharding (README, "The loop").

## 19. SFT v1-v5 (30 Nov - 2 Dec)

The logs are `results/sft/` and the evaluations `results/sft3_eval`, `sft4_eval`, `sft5_eval` and `gsm8k_sft2b`.
The SFT lr is a factor times the pretraining peak, moved to the SFT batch by the batch rule.
- **v1** (mwdf only, 2 epochs, 8 rows), lr factor 0.1 / 0.3: SFT held-out 0.823 / 0.684; pretraining held-out
  0.749 / 0.801.
  - 0.3 learned the conversations better and forgot more.
  - The second epoch barely helped and made the forgetting jump.
  - **Decided:** factor 0.1 from v2 on, and one pass with replay instead of epochs.
- **v2** (mwdf + Kimi + 10% pretraining replay, documents masked): mwdf 0.812, pretraining 0.6966.
- **v3 to v5** added the generated LessWrong dialogues, articles, threads and raw corpus in the user's mixes. All
  the decisions were the user's data choices; the README has every number.
  - v5 reached lwraw 2.694 (v4 2.747).
  - GSM8K stayed at 16-28% throughout, with no significant difference between versions.

## 20. Quick tests for the mix_v3 run: weight decay, MTP, loops, context (7 Dec)

These were the user's four candidates, tested on the main model at 3 epochs of a 157M-token subset of mix_v3
(1,800 steps on Olivia) and of a 45.5M subset (520 steps on birget). Held-out against the base run:

| change | Olivia, 1,800 steps | birget, 520 steps | cost per step |
|---|---|---|---|
| base (wd 0.1) | 0.8560 | 1.0354 | 1 |
| weight decay 0.3 | **-0.018** | -0.011 | 1.0 |
| context 8,192 | -0.016 (all of it on the long Kimi conversations) | -0.005 | 1.12-1.16 |
| MTP head (weight 0.3) | -0.014 | -0.007 | 1.04-1.10 |
| 4 loops instead of 3 | not run (budget) | -0.002 | 2.16 |

Weight decay 0.3 was behind until about step 1,000, then ahead by more each epoch: it memorizes less, which matters
because these subsets were repeated three times.

**Decided** (the user: "wd -> 0.3, 8k context and mtp head. 3 loops"): `weight_decay` 0.3, `ctx` 8192, `mtp` 1 with
`mtp_weight` 0.3, `loops` 3. `mtp_weight` 0.3 was set when the head was written and never swept. These are single
runs on small repeated subsets. The README notes that the overfitting there is exaggerated.

## 21. The mix_v3 run (7-9 Dec): main, cooldown, SFT

- **Main** `m1207_145816`: 3 epochs of mix_v3 at rows of 8,192, 64 rows per step, lr 1.32e-3 effective,
  warmup 100. It stopped at step 23,520, before the decay (the user: "make it so the run stops before learning
  rate anneal", "Yes 20% decay").
- **Cooldown** `m1208_161822`: steps 23,520 -> 31,308 at 16 rows of 32,768, agentic traces 45% + replay 55%,
  documents masked, RoPE base 1e6. lr linear from the peak to 20% of it. This was master's plan of 8 Dec,
  approved by the user, who also said "lengthen cooldown" and, on RoPE 1e6, "monitor and if it causes instability,
  try 100k and if doesn't work drop". It did not cause instability, so 1e6 stayed.
- **SFT** `m1209_073133`: successful agentic traces with the loss on assistant turns + replay. lr continued the
  cooldown's line from 20% to 1%, with the optimizer state carried over.

## 22. The December run (23 Dec): 20 layers, 288 GPU-hours

`m1223_204517`. The plan is `plans/run_dec23.md`, written by master and approved by the user ("Ok to start now").
How it was started, exactly: `m1223_204517_launch/` (its config file, the argv of both phases, the sbatch lines,
with private paths replaced) and `../results/m1223_204517.config.json`.
- **Model:** the user asked how high MFU gets with width 1,280, 20 layers and layers 5-14 looped 3 times (22 Dec).
  The README, "20 layers", has the measurement. The other widths follow the user's `architecture.md` rules:
  - experts of d/4 = 320;
  - heads of 128, so 10 query heads, which with 2 key/value heads makes `kv_ratio` 5;
  - 256 experts, top 8 with one always on.
- **Speed settings:** `fast20=1`, micro-batch 4 rows, `kda_segments=-1` and `--shard 2` for the main phase at 8k.
  These come from the Codex agent's MFU study in `../docs/mfu/`: FAST20.md and TUNE.md for the 8k fast path (23.1%
  MFU at 128 rows of 8,192), REPORT.md and EXPERIMENTS.md for every trial, DESIGN.md and PLAN.md for its approach.
  - 128 rows per step instead of 64 was chosen there for MFU (13.3% against 13.1% in the first benchmark, more
    with the fast path).
  - It keeps 1M tokens per step, the same as 32 rows of 32,768 in the cooldown.
  - The cooldown runs on the original path: `fast20=0`, `--shard 3`, micro-batch 2, `recompute_qkv=1`,
    `recompute_moe=14`, at 13.35% MFU at 32k in the same study.
- **Document masking:** none in the main phase. fast20 has no document-reset kernels, and the plan allowed
  dropping masking in that case. The cooldown masks documents.
- **Schedule** (the user: "anneal down to 0.1 frac. Then down from 0.1 peak to 0.01 peak over sft"):
  - warmup 100 steps;
  - constant to 85% of the main phase (step 31,402), the fraction set in master's plan;
  - linear to 0.1 of the peak at step 42,574, the end of the cooldown;
  - SFT 0.1 -> 0.01, optimizer state carried over.
- **Steps:** set by the token counts of the built corpora. Main is 36,943 steps (38.75B tokens: articles x3,
  raw x4, code/maths x2, Kimi x2, agentic x2, the user's pass counts). Cooldown 5,631, SFT 1,719.
- **Peak lr** 1.502e-3 = `lr` 2e-3 (question 16) x 2^0.4 for rows of 8,192 (`lr=0.0026390`) x (128/64)^0.4
  (`batch_horizon`) x (42,574/5,200)^-0.4 (`steps_horizon` over main + cooldown). The plan noted that this peak had
  never been run on this model. A 2-GPU stability run of 194 steps (`results/run23_tests/run23/stab2*`) and the
  first job's ~500 steps were the check. Both were stable, so the rate stayed.

## The December run's hyperparameters and where each comes from

The exact launch files are in `m1223_204517_launch/`.

| setting | value | origin |
|---|---|---|
| n_layer, d_model | 20, 1,280 | The user's choice for the MFU study (22 Dec); d = 64 x n_layer by `architecture.md`. Not swept at this size. |
| loops | 3 (layers 5-14) | Question 17 (-0.0136 at 16 layers). 4 loops: question 20, no gain for 2.2x time. |
| block_sublayers | 8 | Question 17: equal loss to 4, 6% faster. Finer (2): question 14, worse. |
| n_expert, top_k, always_on | 256, 8, 1 | The spec had 256 experts of 384. 128 from 24 Nov (question 2). 256 of d/4 since the user's `architecture.md` of 29 Nov (question 16). top_k 8 from the spec, not swept. The always-on expert came with the main config of 24 Nov (question 2) and was not tested on its own. |
| d_expert | 320 (d/4) | `architecture.md`, question 16. |
| head_dim, kda_head_dim | 128, 128 | `architecture.md`, question 16. KDA 64 vs 32: question 10. 128 was not compared with 64. |
| n_head, kv_ratio | 10, 5 | Follow from d 1,280 / 128, with 2 key/value heads as in the 16-layer model. GQA: question 6. kv_ratio 5 not swept. |
| kda_ratio | 3 | Question 10. |
| kda_floor, kda_conv, lr_kda_knob | -5, 4, 1 | Question 10 (floor -2.5 and knobs 0.5-2 tried). kda_conv 4 from Kimi Linear, not swept. |
| attn_gate, attn_qgate | both on | Question 9 (1.0605 against 1.0635 / 1.0637). |
| qk-norm, qk_scale_init | on, 2 | Question 3. qk_scale_init 2 not swept. |
| gate_norm, norm_gain | on, on | Question 3 (0.862 and 0.857 without, against 0.844). |
| input-embedding RMSNorm, no wd on it | on | Question 13 (1.0403 -> 1.0320). |
| vocab | 32,768 | The 23 Nov spec. mix_v3's tokenizer (README, "The corpus"). |
| ctx | 8,192 main; 32,768 cooldown and SFT | Main: question 20. 32k for the long agentic traces: the cooldown plan of 8 Dec (question 21), kept by the December plan. |
| rope_base | 1e6 from step 0 | Introduced for the 32k cooldown on 8 Dec (question 21; monitored, stable). From step 0 in December so that only the context length changes at the cooldown (December plan). Not swept. |
| doc_mask | off in main, on in cooldown/SFT | Question 22: fast20 cannot mask. Masked SFT since v2 (question 19). Masking itself was never ablated. |
| mtp, mtp_weight | 1, 0.3 | Question 20 (-0.014). The weight is carried over, not swept. |
| batch | 128 x 8,192 main; 32 x 32,768 cooldown/SFT | December plan: 1M tokens per step in every phase. 128 rows for MFU (docs/mfu). |
| lr (config) | 2e-3 (written 0.0026390 for rows of 8,192) | Question 16 (2e-3 best of 1.4e-3 / 2e-3 / 3e-3 on the 16-layer model). Not swept at 20 layers. |
| steps_horizon | -0.4 | Question 4. |
| batch_horizon | 0.4 | Question 7. |
| peak lr | 1.502e-3 | Computed (question 22). Checked for stability, not swept. |
| warmup_steps | 100 | The 23 Nov spec. Carried over, not swept. |
| schedule | constant, linear decay from 85% of main to 0.1 x peak at the end of the cooldown; SFT 0.1 -> 0.01 | The user's words and master's plan (question 22). Linear rather than 1 - sqrt: question 9. The 85% point and the 0.1 floor were not swept. |
| weight_decay | 0.3 | Question 20 (-0.018 at 3 epochs). At one epoch 0.1 was best (question 5). |
| Muon momentum, ns_steps | 0.95, 5 | 23 Nov spec. ns 3 worse (question 6). Momentum 0.9 only tried inside the NorMuon grid (question 13). |
| Adam betas, eps | (0.9, 0.95), 1e-8 | 23 Nov spec. eps x0.1 slightly worse (question 6). Betas not swept. |
| lr_mlp_knob | 0.5 | Question 16 (layer-0 routing). Question 17 confirmed it with the loop. |
| lr_router_knob, lr_emb_knob, lr_attnres_knob, lr_bias_knob | 0.6, 5.0, 0.5, 2.0 | The Codex agent's 1,000-step sweeps on the 12-layer model (question 11). How it got from the sweeps to these values is not recorded. Not swept since. |
| lr_attn_gate_knob (Adam) | 1.0 | Question 13. |
| lr_unemb_knob, lr_attn_knob | 1, 1 | Question 9 (unembedding flat 0.1-9). Attention knob 1 by definition (lr is the attention rate). |
| bias_rate | 3e-3 (x lr_bias_knob 2) | Question 16. |
| bias_off_frac | 0.05 | 23 Nov spec (the selection bias stops moving in the last 5% of steps). Not swept. |
| init_std, emb_std, norm_eps | 0.01, 0.1, 3e-7 | Question 11 (Codex sweeps, rounded). Not swept since. |
| zero-init outputs, depth mixes start as averages, value gates at 0.5 | | The 23 Nov spec (the user's `optimizer.md`). Not swept. |
| fast20, micro_seqs 4, kda_segments -1, --shard 2 (main); fast20 0, micro 2, shard 3, recompute_qkv 1, recompute_moe 14 (cooldown) | | Speed only, no effect on the result beyond kernel rounding: `docs/mfu/` and question 22. |
| corpus mix and passes | articles x3, raw x4, code/maths x2, Kimi x2, agentic x2; cooldown and SFT mixes | The user's data choices in `plans/run_dec23.md` ("two passes across all the data", more passes over the rationalist data, a full pass over raw LessWrong in the cooldown). Not ablated. |
| SFT lr | 0.1 -> 0.01 of the peak | The user. 0.1 rather than 0.3: SFT v1 (question 19). |

## The files

- `results/<id>.jsonl`: train.py's step log. One record per logged step, plus `eval` (held-out per set), `sample`,
  `mix` (routing and depth-mix statistics), `data`, `passes` and `final` records.
- `results/<id>.config.json` (tracked as plain files in `../results/`): the config of the run.
  `../results/live_runs.json` and `results/archive/runs_before_mix_v2.json` (here) are the run lists with launch
  lines.
- `logs/<id>.json`: the run's summary (speed, memory, MFU, final numbers). Where its "log" array is a copy of the step
  log, it is stored as line ranges of the step log and rebuilt exactly by `pack_logs.py unpack`.
- `logs/<id>.out`, `logs/slurm-<job>.out`: the outputs of the runs and test jobs.
- `logs/test_*`, `q14_*`, `diag_*`, `profile_*`, `bench_*`, `half14.*`, `val_run.jsonl`: side tests of the early
  days.
- `results/sft/`, `sft3_eval/`, `sft4_eval/`, `sft5_eval/`, `gsm8k_sft2b/`: the SFT logs and evaluations.
- `results/archive/page_mix/`: the comparison page's data of the archived runs.
- `results/bench20/`: the 20-layer MFU benchmark of 22 Dec.
- `results/run23_tests/`: the December run's tests (resume test, stability run, Codex checks, their Slurm
  outputs).
- `results/eval_bpb*`, `results/corpora/`: tracked as plain files in `../results/`.
- `birget_dev/` (added by birget_master, 24 Dec): 37 logs and one-off scripts that existed only in birget's code
  copies (SFT v1-v5 checks and smoke tests, the 7 Dec code tests, the cooldown and SFT tests of 8-9 Dec); its README
  lists them. Those copies, and birget's `logs/` (all 264 files contained here), were deleted on 24 Dec.
  `birget_dev/job_logs/` (also 24 Dec): what 98 jobs on birget printed between 25 Nov and 9 Dec (tokenizer and corpus
  builds, checks and profiles of the model code, evaluations, everything the SFT runs v1 to v5 printed).
- Not here yet: the December run's own step log (it is still running). Add it with `scripts/pack_logs.py pack
  --skip none` when it ends.
