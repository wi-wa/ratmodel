# 20 GH200-hour MoE pretraining spec: implementation

A mixture-of-experts language model (16 layers, d = 1,024, 256 SwiGLU experts of width 256 per layer, top-8 routing,
attention heads of 128, block attention residuals, Kimi Delta Attention with heads of 128 in three of every four layers,
Muon + Adam; 172.3M active and 3.29B parameters in all; see "The main model since 29 Nov") and the tools to train it and compare runs of it. A run goes to one of three
machines, with the same code and the same corpus on each: Olivia (GH200), birget (A100) or Modal (H200). Since 24 Dec 2026
only Olivia is in use: birget and Modal are retired (see "The three machines"). The
architecture and the optimizer are written down in `../user_notes/` (the user's files; as of 27 Nov 2026 they
describe the model as it is here, KDA layers included).

## The main model since 29 Nov

The user's `architecture.md` of 29 Nov: 256 experts of width d/4 (was 128 of d/2: the same parameters in all, half of
them active per token), attention heads of 128 (was 64; 8 query heads on 2 key/value heads at d 1,024), KDA heads of
128 (was 64; 8 heads, a state twice as large per layer), and 16 layers in `configs/main.json` (`n_layer` must be a
multiple of 8 with these widths). All are the defaults in `src/config.py`; the earlier widths still run when given
(`head_dim=64 kda_head_dim=64 n_expert=128 d_expert=...`, `check.py real old`).

- New kernels: the KDA recurrence for heads of 128 (`fwd4_k`, `bwd4_k`, `chunkmat_k` in `kda.cu`: a block of four warps
  per chain, the next chunk fetched while one is worked on, Aq and M of all chunks beforehand); the kernels around it,
  the depth mix (`mix_bwd2_k`), SwiGLU and the query-side gate at these widths. `check_kda.py` and `check_swiglu.py`
  test them against PyTorch.
- A bug found on the way: the SwiGLU kernels at expert width 512 (the 16-layer model of 28 Nov) put the [rows, h]
  arrays in another column order than H's pairs, so 496 of 512 units got another unit's gradient. Every 16-layer run
  before 29 Nov 13:00 trained on wrong expert gradients and diverged at step ~130 (m1128_221556, m1128_223807,
  m1129_090847 and three knob runs: void). Fixed; widths 384 and 64 were never affected.
- Speed on one GH200, 64 rows of 4,096, micro-batches of 16 (the most that fit: 97.9 of 102 GB; `micro_tokens` 65,536):
  1,954 ms per step (14.0% MFU) as first written, about 1,630 ms (16.8%) after: the depth mix without register
  spills, the KDA prefetch and per-chunk matrices, quack's autotuning (`MOE_QUACK_TUNED`, on: 1.5 minutes at a run's
  start), the router logits by cuBLAS, Newton-Schulz for all layers at once. MFU counts the 172.3M active parameters
  only; with the unembedding it is about 19.7%. Where the rest goes (per step): the KDA recurrence ~235 ms, depth
  mixes ~250 ms, the unembedding ~95 ms, attention over the row ~70 ms, the optimizer ~97 ms, elementwise work of the
  KDA and expert layers ~300 ms; the active-parameter products ~570 ms.

## The loop (since 29 Nov, the default)

The user: "3x loops of the middle half of layers": at 16 layers, layers 1-4 once, layers 5-12 three times in a row with
the same weights, layers 13-16 once: 32 layer passes (`loops` in `src/config.py`, fixed, 3; `loops=1` is the model
without it). Read beforehand: Thinking Machines' Inkling 2 Mini (24 layers, the middle 12 looped 3x, block attention
residuals; their passes see the previous pass only, through a gated "message"). Here, as the user chose:

- every layer pass has its own pre-norm gains and depth queries (`gains [32, 4, d]`); all other weights are shared,
  the router bias too (balanced on the three passes' load together; the load statistics are per layer, passes summed);
- the depth mixes see every earlier block, earlier passes' too (no gate: the depth softmax over the earlier passes is
  the gate). `block_sublayers` counts along the unrolled model: 4 (2 layer passes) gives 16 blocks and mixes of up to
  17 sources, 8 (the default since 29 Nov) gives 8 blocks and mixes of up to 9;
- attention and KDA of a pass work on the row as usual (no keys, values or states carried from one pass to the next);
  the sampler keeps keys, values and states per pass;
- MFU and launch.py's time limit count a looped layer once per pass (`cfg.flop_params()`: 344.7M active per token as
  computed, against 172.4M active parameters); the micro-batch is derived for twice the activations (8 rows of 4,096:
  95.7 GB of 102).

Kernels: the depth mix of many sources at d 1,024 (`mix_fwd3_k`, `mix_bwd3_k` in moek.cu: four warps per row, each a
quarter of the columns, row sums through shared memory and a named barrier per row group), up to 17 sources; also
used without the loop (the backward for every mix, the forward from 8 sources: faster, `check_mix.py time`). The KDA
forward for heads of 128 takes 8 warps per chain when a micro-batch has fewer than 100 chains (the backward stays at 4,
slower with 8). Tests: `check.py` in fp32 equals the reference with the loop in every mode (cos 1.00000); in bf16 the
looped test models are chaotic (the bf16 reference itself is at cos 0.1-0.9 of the fp32 one: rounding flips expert
choices across 16-32 sublayers of large random weights), so the kernels are checked on their own (`check_mix.py`,
`check_kda.py`) and by a 200-step run (train loss 4.43 at steps 190-199 against 4.49 for main_v2, m1129_155828).

Speed on one GH200, 64 rows of 4,096 (29 Nov): without the loop 1,589 ms per step, 17.2% MFU (micro-batch 16); with it
3.66 s, 15.0% (micro-batch 8), with `block_sublayers=8` 3.43 s, 16.0%. The loss against the doubled work is
mostly the micro-batch of 8 rows that memory allows: without the loop, 8 rows instead of 16 cost 30% more per step
(KDA recurrence, a serial chain per row and head, takes about as long for half the chains; the expert weight-gradient
products and the per-call costs of routing double). The 17-source mixes add ~140 ms per step.

KDA recomputation (`recompute`, default on for looped models since 30 Nov): a KDA layer keeps only its projections'
outputs (QKV and the small ones) for the backward and computes the rest again there (`_kda_inner`: the recurrence's
inputs, the recurrence with its chunk states, the gated norm); that halves the activations, so the micro-batch is 16
rows instead of 8 (97.1 GB): 3.27 s per step instead of 3.52 on one GH200 (16.8% MFU). Without the loop it is off: 32
rows do not fit even with it, and at the same rows it costs 8%. Checks: `check_recompute.py` (gradients at the bf16
noise level), `check.py small norecomp`, 40 training steps with and without at 8 rows: losses equal to 1e-4.

Results (2,000 steps, 64 rows, lr 2e-3, bias_rate 3e-3; held-out bits per byte): main_v2 without the loop 0.9003
(m1129_155828); with the loop 0.8868 (m1129_191222, block_sublayers 4; layer 0 routing 7.3x at the end), 0.8868
(m1129_191223, block_sublayers 8; 6% faster), 0.8867 (m1129_210415, block_sublayers 8 and lr_mlp_knob 0.5 on 2 GPUs:
layer 0 at 1.3x, 66 min instead of 118). The loop gains 0.0136 at the same tokens for twice the compute per token. Since
then the default: block_sublayers 8, lr_mlp_knob 0.5 (configs/main.json). Not yet known: whether a run without the loop
at the same compute (4,000 steps) does as well.

## Layout

| Path | What |
| --- | --- |
| `src/config.py` | Every setting. The fixed values are hardcoded here, the widths are derived from `n_layer`, and the free values come from the config file. It also names the corpus in use. |
| `configs/main.json` | Main config: the free values only (layers, three init/norm constants, rows per step, `lr`, `steps_horizon`, `batch_horizon`, `total_steps`, five per-module knobs, `eval_n`, `ckpt_n`, `sample_n` and the eight visualization samples). `train.py --config` and `launch.py` refuse a file that holds a fixed value or lacks a free one. |
| `src/ref_model.py` | Reference: the spec in plain PyTorch with autograd. Slow; the oracle for tests. |
| `src/fast_model.py` | The model that trains: hand-written forward/backward, fp32 masters + accumulators, bf16 compute. |
| `src/optim.py` | Muon (batched Newton–Schulz per expert), Adam group (embeddings, depth queries and gains, attention scales), router bias balancing, idle-expert guard. |
| `src/cuda/moek.cu`, `src/cuda/kda.cu`, `src/cuda_ext.py` | CUDA kernels built with `nvcc` at first use, for the GPU they run on: depth-mix + pre-norm (fwd/bwd), routing top-k, SwiGLU backward, cross-entropy, the query-side value gate, the experts' SwiGLU on the A100 path, and the KDA layers (`kda.cu`, see "KDA layers"). |
| `src/kernels.py` | Triton kernels: RoPE with QK-norm, expert-row combine, Muon prep/apply (and fp32-capable fallbacks of the CUDA ones). |
| `src/packing.py` | Cuts the training documents into sequences of at most a row and packs them into rows, over as many passes as a run needs. |
| `src/sample.py` | Completions of the config's visualization samples during a run (fp32, keys and values kept), and the tokenizer. |
| `src/diag.py` | The tracking record of a run (`mix_stats`, see below) and diagnostics (`train.py --diag "0,50,..."`). |
| `src/parallel.py` | Data parallelism (`train.py --gpus N`, `launch.py gpus=N`): one process per GPU of one machine, each with the whole model and an equal share of every step's rows; the gradients are summed before the optimizer step; sharded (`--shard`, default): each layer's Muon matrices are summed into and stepped by one owner GPU, overlapped with the backward. |
| `scripts/train.py` | The training loop: rows from the corpus, logging, held-out loss, samples, checkpoints, throughput and profile. |
| `scripts/local_values.py`, `scripts/local.sh` | The private values (cluster account and folders, birget's folders, page host) from `scripts/local.env` (git-ignored) or the environment: "Local values". |
| `scripts/places.py` | The three machines: where the code and the corpora are on each, how the code is copied there, how logs come back. |
| `scripts/run.sh`, `scripts/run.sbatch` | `run.sh <command>`: the command in the machine's software with the settings every run gets; everything that starts `train.py` goes through it. `run.sbatch`: the Slurm job on Olivia that calls it. |
| `scripts/launch.py` | Starts one run with `configs/main.json` on a machine (`on=olivia|birget|modal`) and lists it on the comparison page. |
| `scripts/modal_app.py`, `scripts/modal_fetch.py` | The container of a run on Modal, and the helper through which the tracker reads its log. Both are used on birget, where the Modal login is. |
| `scripts/track.py`, `scripts/make_compare.py`, `scripts/compare_template.html`, `scripts/page_state.py` | The comparison page (aviz `sweeps_ablations_plots`). The runs it shows are listed in `results/live_runs.json`; `track.py` runs permanently (`arun` run `moe-track`) and republishes the page while a listed run is queued or running; `page_state.py` (`moe-page-state`) keeps the page's row list. |
| `scripts/backup.sh` | Copies Olivia's `logs/` into `logs/` here (never deletes). Until 24 Dec 2026 it also copied birget's logs and this folder to the backup on birget (frozen since 9 Dec); birget is retired. The copy off this machine is `run_logs/` in git (`scripts/pack_logs.py`). |
| `scripts/oj` | "Copy the code, run one command as an Olivia job, wait, print its output": the tests that stay off the page. |
| `scripts/check.py`, `check_kda.py`, `check_swiglu.py`, `check_optim.py`, `check_sample.py`, `check_rope.py`, `check_attn.py`, `check_packing.py`, `ckpt_test.sh`, `check_all.sh` | Tests: gradients against the reference, the KDA kernels, the A100 path's SwiGLU kernel, the optimizer, the sampler, the RoPE / QK-norm / value-gate kernels, FlashAttention-4 with grouped-query attention, the packing (no GPU), checkpoint and resume. `check_all.sh` runs the GPU ones in one job. |
| `scripts/mix2_build.py`, `scripts/mix2_job.sh` | The corpus `mix_v2_tok32k`, built on Olivia's CPU nodes: web text, traces, LessWrong and Scott, the tokenizer, the tokens, the corpus folder. See "The corpus". |
| `scripts/eval_models.py` | Bits per byte of public models (Hugging Face) on mix_v2's held-out set, weighted like a run's `val_bpb`: the comparison behind the user's loss-capability note. Results in `results/eval_bpb_mix_v2/` (28 Nov: GPT-2 1.100, Qwen2.5-7B 0.637, Gemma 4 31B 0.574 ...). Run in Olivia's container; Gemma 4 needs a newer `transformers` (`$WORK/eval_models/pylib` on `PYTHONPATH`). |
| `results/`, `logs/`, `report_live/`, `page/` | The record of the runs (see "Where the logs are"): step logs and the run list, raw outputs, the built page, the page's row list. `results/corpora/` holds what is kept of the two earlier corpora. |
| `user_notes_before_27nov/` | The user's notes (`../user_notes/`) as they were before 27 Nov 2026, when the user had them brought up to date once (KDA, the query-side gate, vocabulary, row length). They are the user's and read-only otherwise. |

The expert layers use the grouped GEMMs of the `quack` library (`gemm_gated`, `gemm`, `gemm_add_inplace` with
`cu_seqlens_m/k` and `A_idx`): rows are sorted by expert, the token gather and the SwiGLU are fused into the GEMM, and
weight gradients accumulate straight into the fp32 buffers. Of every four layers the first three have Kimi Delta
Attention in place of attention (27 Nov, see "KDA layers") and the fourth has attention: FlashAttention-4
(`flash_attn.cute`) with grouped-query attention, 12 query heads reading 3 key/value heads (`kv_ratio` 4, fixed; query
head h reads key/value head h // 4). Attention was plain multi-head from 24 Nov 11:40 to 25 Nov 16:30, so every run on
the page from that period has 12 key/value heads, and every run before 27 Nov has attention in all 12 layers. Neither
library has kernels for GPUs older than Hopper; on birget's A100 plain PyTorch does those two parts (see "The three
machines"). The KDA kernels are our own and run on both.

Seven settings have changed since the spec of 23 Nov (all fixed in `src/config.py`; the user's notes have them):

- `n_expert` 128, fixed (the spec had 256). `top_k` stays 8, fixed, and includes the always-on expert.
- `always_on` 1: expert 0 of every layer is used by every token, so a token gets it and the 7 best of the other 127.
  It is held in the selection by a large selection bias and left out of the load balancing and the load statistics.
- Each token's input embedding passes through unit-gain RMSNorm across its hidden dimensions before becoming the first
  residual source. `emb_std` sets the initialization scale of the raw table. Adam updates the input table with zero
  weight decay and applies the configured weight decay to the output table.
- QK-norm instead of QK-clip (24 Nov): after RoPE, the query and the key of every head are divided by their rms (no
  gain), and the logits are `Tq[h] * dot(q, k) / sqrt(head_dim)` with one learned scale `Tq` per head (`qk_scale`,
  [layers, heads]). A logit therefore lies within ±`Tq * sqrt(head_dim)`. `Tq` starts at `qk_scale_init` = 2 (logits
  within ±16) and is an Adam parameter at the attention rate (`lr * lr_attn_knob`), without weight decay. In the step
  log `qk` is the largest `Tq * sqrt(head_dim)` of any head, and `qk_mean` / `qk_min` the mean and the smallest.
- Value gate (24 Nov): every token scales its value vector of key/value head `h` by `sigmoid(x @ Wg[:, h])`, with `x` the
  attention's normed input and `Wg` (`w_vg`, [layers, key/value heads, d]) a matrix that starts at
  zero, so every gate starts at 0.5. The `mix` tracking record holds the mean and spread over tokens of every head's
  gate (`vgate`, `vgate_std`).
- Query-side value gate (26 Nov; standard since 27 Nov): every token also scales what its query head `h` read, the
  head's attention output, by `sigmoid(x @ Wqg[:, h])` before the heads are put side by side for `W_o`. `w_qg` is
  [attention layers, query heads, d] and starts at zero. Both value gates use Adam with decoupled weight decay at
  `lr * lr_attn_knob * lr_attn_gate_knob`. The default gate multiplier is 1.0. At lr 3e-3 and 2,000
  steps: key-side gate alone 1.0637, query-side alone 1.0635, both 1.0605. The `mix` record holds `qgate`, `qgate_std`.
- KDA layers (27 Nov): layers 1, 2, 3, 5, 6, 7, 9, 10, 11 (`kda_ratio` 3: three KDA layers, then one attention layer).
  This is the model now (the user, 27 Nov: "make KDA canon"); attention in every layer is the switch `kda_ratio=0`.
  See "KDA layers".

`vocab` (32,768, as in the spec) and `ctx` (4,096) are the vocabulary and the row length of the corpus. The runs
before 26 Nov 15:00 had 16,384 and 2,048, on the earlier corpora.

Switches for one-off comparisons (fixed values, given on the launch command line):

| Switch | What it changes |
| --- | --- |
| `attn_gate=0` | No value gate on the key side. |
| `attn_qgate=0` | No value gate on the query side. |
| `kda_ratio=0` | Attention in every layer: the model before 27 Nov. (`kda_ratio=1`: KDA and attention alternate.) |
| `kda_head_dim=32` | 24 KDA heads of 32 instead of 12 of 64. The kernels have 32 and 64. |
| `kda_floor=-2.5` | The strongest decay a KDA key dimension can have per token, as its log (standard -5: a factor 0.0067). Not below -5: the kernels need exp(16 times it) in fp32. |
| `lr_kda_knob=1.41` | The rate of everything in a KDA layer's attention, relative to `lr`. |
| `norm_gain=0` | The pre-norm gains stay at 1: the gains of the norm in front of every sublayer and of the output norm get no update. The depth queries still learn. |
| `gate_norm=0` | Plain sigmoid expert gates: an expert's output is weighted by its score `s[e]`, not by `s[e] / sum of the selected s`. |

`scripts/check.py <mode> plaingate nogate noqgate nokda`, `scripts/check_sample.py plaingate noqgate nokda` and
`scripts/check_optim.py` test them.

### lr, run length and batch size (`steps_horizon`, `batch_horizon`)
`lr` in the config is the rate of a run of `steps_ref` = 5,200 steps (fixed in `src/config.py`). A run of
`total_steps` steps uses `lr * (total_steps / steps_ref) ** steps_horizon` (`Config.lr_scale`, which also has the batch
size's factor, below); the knobs, the warmup
and the decay multiply that, and the weight decay follows it. The selection-bias step does not.
The schedule over a run: a linear warmup over the first 100 steps, then constant, then a linear cool-down to zero over
the last `decay_frac` = 40% of the steps. (A cool-down of `1 - sqrt(t)` over the last 20% was tried on 26 Nov, the
three rows "sqrt cool-down" with `decay_frac` 0.2 in their Config window: at lr 3e-3 it gave 1.0739 against 1.0637.)
`lr` 2e-3 and `steps_horizon` -0.4 are free values in `configs/main.json` (2e-3 since 28 Nov 2026, the user; 1.25e-3
from the Codex sweep before). On mix_v2 (rows of 4,096, 64 rows, 2,000 steps; 28 Nov): 0.625e-3 gave 0.9444, 1.25e-3
0.9274, 2.5e-3 0.9231, 3e-3 0.9244 (held-out bits per byte): flat from 2.5e-3 to 3e-3. Block attention residuals twice
as fine (`block_sublayers=2`, a source per 2 sublayers) at 3e-3: 0.9274 against 0.9244, and 11% slower per step; the
default stays at 4 (the user: "it didn't work"). Before, on mix_v1: 3e-3 was
the best of four at 2,000 steps (0.75e-3 1.0877, 1.5e-3 1.0778, 3e-3 1.0646, 6e-3 1.0689). The exponent was fitted, on the earlier corpus, on the lr pairs of
the 2.5 to 160 minute runs of 25 Nov (the best lr falls from about 3e-3 at 10 minutes to about 0.9e-3 at 160 minutes;
a free fit gives -0.45 with lr 1.7e-3 at 5,200 steps, the fit through lr 2e-3 at 20 minutes gives -0.37 to -0.44).
With 0 every length gets the same lr, as in all runs before 25 Nov 06:00: `steps_horizon=0 lr=<value>` on the launch
line repeats one of those. `train.py` prints the lr of the run's length; the page shows it in front of the config's lr.

| Steps | lr with `lr` 3e-3, `steps_ref` 5,200, `steps_horizon` -0.4 |
| --- | --- |
| 616 | 7.0e-3 |
| 1,273 | 5.3e-3 |
| 2,000 (the main config) | 4.4e-3 |
| 2,540 | 4.0e-3 |
| 5,212 | 3.0e-3 |
| 10,465 | 2.3e-3 |
| 20,970 | 1.7e-3 |
| about 157,500 | 7.7e-4 |

`lr` is also the rate of steps of `batch_ref` = 64 rows (fixed in `src/config.py`): a run with `batch_seqs` rows per step
uses the above times `(batch_seqs / batch_ref) ** batch_horizon`. `batch_horizon` 0.4 is a free value in
`configs/main.json` since 27 Nov 2026 (the user: "look at the optimal batch size results and set horizon batch
coefficient"); with 0 every batch size gets the same lr, as in every run before. At 64 rows nothing changes.

| Rows per step | 32 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- |
| Factor on lr | 0.76 | 1 | 1.32 | 1.74 | 2.30 |

The 0.4 is fitted on the batch-size sweep of 25 Nov (the rows "bs 2" to "bs 512" on the page: the earlier web-only
corpus, attention in every layer, 2,540 steps at every batch size, two rates each, the lr given as here for 5,200
steps):

| Rows per step | lr and held-out | lr and held-out | Best lr (estimate) |
| --- | --- | --- | --- |
| 2 | 3.75e-4: 1.6663 | 7.5e-4: 1.6626 | 6.4e-4 |
| 4 | 3.75e-4: 1.4210 | 7.5e-4: 1.3989 | above 7.5e-4 |
| 8 | 3.75e-4: 1.2874 | 7.5e-4: 1.2792 | 7.9e-4 |
| 16 | 3.75e-4: 1.1746 | 7.5e-4: 1.1720 | 6.0e-4 |
| 32 | 7.5e-4: 1.0752 | 1.5e-3: 1.0937 | below 7.5e-4 |
| 64 | 0.75e-3: 1.0149, 1.5e-3: 1.0054 | 3e-3: 1.0102 | 1.7e-3 |
| 128 | 1.5e-3: 0.9586 | 3e-3: 0.9606 | 1.9e-3 |
| 256 | 1.5e-3: 0.9163 | 3e-3: 0.9137 | 2.4e-3 |
| 512 | 3e-3: 0.8721 | 6e-3: 0.8742 | 3.8e-3 |

(64 rows: the three rates of 25 Nov 15:54 on the same text with the first tokenizer; they also give how fast the loss
rises away from the best rate, 0.007 one doubling away, and with that the estimate from two rates.) From 64 to 512 rows
the best lr grows as the batch size to the power 0.39, with about 0.16 either way: the two rates of a batch size
differ by 0.002 to 0.003 there, less than two runs of one config do. It is not one power law over the whole range:
from 2 to 32 rows the best lr stays between 6e-4 and 8e-4. So 0.4 is for scaling up from 64 rows; with 1.5e-3 at 64
rows it puts every batch size from 4 to 512 between or next to the two rates that were tried.
What it does not cover: the corpus in use and the KDA model, where `lr` is 3e-3 at 64 rows (tried at 2,000 steps
only). A run of 512 rows from the main config now uses 2.3 times 3e-3, where the runs of 512 rows so far had 3e-3;
`batch_horizon=0` on the launch line repeats one of those.

## KDA layers
Kimi Delta Attention (Kimi Linear, arXiv 2510.26692) in place of attention, since 27 Nov 2026 in three of every four
layers (`kda_ratio` 3; layers 4, 8 and 12 keep grouped-query attention). A KDA layer has no positional encoding and
reads the past through a state of fixed size instead of through all earlier tokens.

**What a layer computes** (`src/ref_model.py`: `kda_inputs`, `kda_scan`, `kda_output`). From the layer's normed input
`x`, with 12 heads of `kda_head_dim` = 64 keys and 64 values each:

- `q`, `k`, `v` = SiLU of a causal 4-tap filter along the row (one filter per column, `kda_conv` [3d, 4], starting as
  the identity) of `x @ W_q`, `x @ W_k`, `x @ W_v`; `q` and `k` are scaled to unit length per head.
- The log of the decay per token of every key dimension, `g = kda_floor * sigmoid(exp(alog[head]) * (x @ f1 @ f2 + dt))`,
  lies between `kda_floor` = -5 and 0 (the bounded form of Kimi's code). The write strength of every head is
  `beta = sigmoid(x @ b)`.
- Every head keeps a state `S` [64 keys, 64 values], zero at the start of a row. At every token:
  `S <- exp(g) * S` (each key dimension by its own factor), `S <- S + beta k (v - S^T k)^T` (the delta rule: write what
  `v` lacks of what the state returns for `k`), and the head reads `o = S^T q`.
- The output is `o` at unit rms per head, times a gain `kda_on` [64], times the gate `sigmoid(x @ g1 @ g2 + kda_gb)`,
  through `W_o` (which starts at zero, as in the attention layers).

`W_q`, `W_k`, `W_v`, `f1` [64, d], `g1` [64, d] and `b` [12, d] are one matrix `kda_w` [KDA layers, 3d + 2 * 64 + 12, d]
(one product gives all six); `kda_f2`, `kda_g2` are [d, 64]. Muon steps each of the nine matrices separately (those of
one shape in one batch); the
filters, `kda_alog`, `kda_dt`, `kda_gb` and `kda_on` are Adam parameters without weight decay. All of them have the
rate `lr * lr_kda_knob` (a fixed 1.0). The model has 113.8M active parameters with them (104.0M with attention in every
layer): a KDA layer has three full d x d projections where grouped-query attention has one and two quarter ones.

**How it is computed** (`src/cuda/kda.cu`, through `src/cuda_ext.py`; `FastModel._kda_fwd`, `_kda_bwd`). The recurrence
is done 16 tokens at a time: inside a chunk the tokens' writes are a small triangular system, and the state is touched
once per chunk. Three kinds of kernel:

| Kernel | What it does | ms per layer on a GH200 (64 rows of 1,664 tokens) |
| --- | --- | --- |
| `prep_k`, `prep_bwd_k` + `conv_bwd_k` | Everything per element in front of the recurrence: the filters, SiLU, the scaling to unit length, the decays and their running sums over the chunk. | 0.58 forward, 1.59 backward |
| `fwd_k`, `bwd_k` | The recurrence. One warp runs one head of one row from its first token to its last (backward: from its last to its first), holds the head's state in its registers and does the matrix products on the tensor cores; the forward pass keeps the state at the start of every chunk (bf16) for the backward pass. | 1.02 forward, 1.98 backward |
| `out_fwd_k`, `out_bwd_k` | The per-head rms, gain and output gate. | 0.18 forward, 0.33 backward |

(The library the paper's authors use, flash-linear-attention's `chunk_kda`, takes 2.3 ms forward and 7.5 ms backward
for the recurrence at this shape; FlashAttention-4 takes 1.0 + 2.7 ms for the attention it replaces.) The kernels exist
for d = 768 with heads of 64 or 32 and for the small test widths; rows must be a multiple of 16 tokens. On birget's
A100 the same kernels run. `kda_backend="torch"` does a layer in PyTorch with autograd, a token at a time: what the
kernels are tested against, far too slow to train with.

What limits these kernels, as measured, in case they are worked on again:
- A recurrence chain is one long dependency, and a GPU core (SM) runs about as many chains at once as it has
  instruction schedulers (4): with the 5.8 chains per SM of a micro-batch the kernel is bound by how many instructions
  a chunk costs, not by the tensor cores (removing every tensor-core instruction changes its time by 7%). More warps
  per chain do not help. All chains of a micro-batch must fit on the GPU at once, 6 per SM, or the rest wait for a
  second round and the kernel takes 1.6 times as long: `bwd_k` uses all 255 registers a thread can have, and 34,112
  of the 37,888 bytes of shared memory that 6 chains leave each (228 KB per SM, less 1 KB that CUDA keeps per block).
- The kernels around the recurrence were first written the obvious way and took 2.5 times as long: an exact division
  is a dozen instructions and a subroutine call (`__fdividef` or the PTX `rcp.approx` is one), `__expf` is five (the PTX
  `ex2.approx` is one), a 64-bit remainder per row is a call, and addresses computed from a 64-bit row number cost more
  than the arithmetic. Count the instructions per row with `cuobjdump -sass` before timing anything.

**Tests.** `scripts/check_kda.py`: the recurrence kernels against `kda_scan` in fp64 with autograd (among the cases:
decays at the floor for whole chunks, write strengths down to zero), the kernels around it against `kda_inputs` /
`kda_output`, one whole layer by the kernels against the layer in PyTorch, and the recurrence's time. `scripts/check.py`, `check_sample.py` and `check_optim.py` cover the model with KDA layers (`nokda`:
without). The sampler (`src/sample.py`) keeps a KDA layer's state and the last three projections its filters read.

**Speed.** On Olivia, 64 rows of 1,664 tokens per step, both models in one job, twice 40 steps each in turn (27 Nov):
413.4 ms per step with KDA layers (258k tokens/s; forward and backward 341.7 ms, optimizer 71.7 ms) and 383.9 ms with
attention in every layer (`kda_ratio=0`; 313.8 ms and 69.9 ms). Counting active parameters that is an MFU of 17.8%
against 17.5%. (The first version of the kernels took 459.6 ms: 16.0%.) Measure the two in one job: under the power cap
a node's clock differs by 5 to 10% from job to job (the all-attention model took 377 ms in a job of 26 Nov and 383 to
390 ms in the jobs of 27 Nov). GPU memory: about 75 GB against 55 GB, the forward pass keeps a KDA layer's states and
inputs for its backward pass. On birget's A100: 1.12 s per step (all-attention: 1.08 s), 76 GB (78 GB of its 80 while samples are written).

**Precision.** The kernels round to bf16 what the tensor cores read, so a KDA layer's output and gradients differ from
the definition by 0.3 to 0.7% (measured at a trained state, after 700 steps, layer by layer on the inputs of a real
batch). The exception is the gradient of the decays' parameters (`f1`, `f2`, `kda_dt`): 1.2 to 4.5% off, because the
gradient of the summed log decays is put together from gradients that are already bf16 (`qb dqb + kb dkb - kt dkt` in
`prep_bwd_k`), and its parts cancel, in a token and over the tokens, where the rounding does not. Forming it in `bwd_k`
from the fp32 sums halved that (0.5 to 2.8%; exact would be 0.5%) for 0.5 ms per layer, 1% of a step. Tried on 27 Nov
and removed again: after Muon's orthogonalisation the update of every matrix is 2 to 3% off anyway (the decays' 3 to
5%). There is no training result for it: its one run (`m1127_031853`) lost three layers to the failure described next.

**A dead layer does not show in the loss.** Until 27 Nov 04:55 (Olivia's clock) `bwd_k` divided by the square of a
token's write strength. Where that square is zero in fp32 (a write logit below about -44) the result was 0 / 0, the
layer's `b` matrix was NaN from the next step on, and the layer wrote nothing from then on: its state stays zero and so
does its output, because the kernels' bf16 stores turn a NaN into 0 (as `f2bf` in `moek.cu` does). The loss only gets
a little worse; what shows it is "nan" as the layer's write strength on the page. This is what the "unstable" runs at
higher KDA rates were: `m1127_010209` (`lr_kda_knob=2`: seven of the nine KDA layers dead by step 1,650, the first at
step 150), `m1127_032018` (1.41: four) and `m1127_031853` (four, from step 1,150). At the standard rate it hit the two
runs whose decays started 4 and 8 times as fast (`m1127_034837`, `m1127_034838`); the other runs at 1 and below had
none in 2,000 steps, but a longer run would have met it. The division is guarded now, `check_kda.py` has write strengths down
to 0, and `train.py` prints a warning when a KDA layer's statistics are NaN.

**Results** (held-out bits per byte after 2,000 steps at lr 3e-3, the main config since 27 Nov; on birget unless
noted; "Code" says which version of the KDA code a run had):

| Run | Code | Held-out mix | web | lesswrong | scott | sft | Training, last 100 steps | KDA layers dead (from step) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Attention in every layer, key-side gate only (birget, 26 Nov) (`m1126_163111`) |  | 1.0646 | 1.0566 | 1.1519 | 1.2683 | 0.9913 | 1.0797 |  |
| Attention in every layer, key-side gate only (Olivia, 26 Nov) (`m1126_204658`) |  | 1.0637 | 1.0558 | 1.1515 | 1.2657 | 0.9858 | 1.0788 |  |
| Attention in every layer, both value gates (Olivia) (`m1126_222846`) |  | 1.0605 | 1.0525 | 1.1490 | 1.2641 | 0.9813 | 1.0753 |  |
| KDA 3:1 (Olivia) (`m1127_040931`) | final | 1.0546 | 1.0467 | 1.1421 | 1.2562 | 0.9835 | 1.0695 | none |
| KDA 3:1 (`m1127_003401`) | first version: PyTorch around the recurrence | 1.0458 | 1.0379 | 1.1356 | 1.2487 | 0.9406 | 1.0613 | none |
| KDA 3:1 (`m1127_013722`) | all kernels, 01:37 | 1.0504 | 1.0425 | 1.1390 | 1.2529 | 0.9633 | 1.0652 | none |
| KDA 3:1 (`m1127_020122`) | all kernels, 02:01 | 1.0501 | 1.0421 | 1.1387 | 1.2522 | 0.9562 | 1.0654 | none |
| KDA 3:1 (`m1127_030135`) | the final kernels | 1.0465 | 1.0386 | 1.1350 | 1.2483 | 0.9466 | 1.0614 | none |
| `lr_kda_knob=0.5` (`m1127_010208`) | first version | 1.0689 | 1.0606 | 1.1575 | 1.2684 | 1.0223 | 1.0835 | none |
| `lr_kda_knob=0.71` (`m1127_030138`) | the final kernels | 1.0601 | 1.0521 | 1.1477 | 1.2644 | 0.9836 | 1.0760 | none |
| `lr_kda_knob=1.41` (`m1127_040529`) | final | 1.0588 | 1.0508 | 1.1461 | 1.2600 | 0.9936 | 1.0733 | none |
| `lr_kda_knob=2` (`m1127_040410`) | final | 1.0510 | 1.0430 | 1.1391 | 1.2546 | 0.9587 | 1.0659 | none |
| `kda_head_dim=32` (24 heads of 32) (`m1127_013723`) | all kernels, 01:37 | 1.0684 | 1.0604 | 1.1545 | 1.2695 | 1.0160 | 1.0834 | none |
| `kda_floor=-2.5` (`m1127_030141`) | the final kernels | 1.0555 | 1.0474 | 1.1427 | 1.2570 | 0.9920 | 1.0698 | none |
| decays that start 2 times as fast (`m1127_034836`) | the final kernels | 1.0584 | 1.0505 | 1.1455 | 1.2591 | 0.9760 | 1.0736 | none |
| decays that start 4 times as fast, layers dead (`m1127_034837`) | the final kernels, before the fix | 1.0646 | 1.0564 | 1.1521 | 1.2648 | 1.0230 | 1.0801 | 3 (1250), 2 (1325), 1 (1550) |
| decays that start 8 times as fast, a layer dead (`m1127_034838`) | the final kernels, before the fix | 1.0657 | 1.0575 | 1.1532 | 1.2663 | 1.0295 | 1.0808 | 1 (725) |
| `lr_kda_knob=2`, layers dead (`m1127_010209`) | first version | 1.1482 | 1.1403 | 1.2305 | 1.3527 | 1.1247 | 1.1634 | 1 (150), 5 (725), 2 (775), 3 (850), 6 (975), 7 (1200), 9 (1650) |
| `lr_kda_knob=1.41`, layers dead (`m1127_032018`) | exact decay gradient, before the fix | 1.0643 | 1.0564 | 1.1517 | 1.2676 | 0.9789 | 1.0802 | 5 (1050), 3 (1075), 2 (1100), 1 (1275) |
| KDA 3:1, layers dead (`m1127_031853`) | exact decay gradient, before the fix | 1.0629 | 1.0551 | 1.1498 | 1.2665 | 0.9733 | 1.0790 | 5 (1150), 2 (1300), 3 (1400), 1 (1525) |

What the runs say:
- Runs of one config differ by more than the knobs do. The five runs of the standard config ended at 1.0458, 1.0465,
  1.0501, 1.0504 (birget) and 1.0546 (Olivia, the final code): they part between steps 400 and 1,000 and keep their
  distance from there. A difference under 0.01 between two single runs says little.
- KDA 3:1 against attention in every layer: 1.046 to 1.055 (mean 1.0495) against 1.0605 with both gates on Olivia and
  1.0646 / 1.0637 with the key-side gate alone on birget / Olivia. On the same machine and in one run each, Olivia,
  the gain is 0.006 (web 0.006, lesswrong 0.007, scott 0.008, sft none); the birget runs are 0.010 to 0.015 below the
  attention run. sft is the set that moves most between runs (0.94 to 0.98). A step of the KDA model takes 8% longer
  (9.4% more active parameters at the same MFU): the Olivia run averaged 410.5 ms per step, an MFU of 17.9%.
- `lr_kda_knob`: 0.5 gives 1.0689 and 0.71 gives 1.0601, both worse than 1. With the fix, 1.41 gives 1.0588 and 2 gives
  1.0510: no better than 1, and no longer a collapse. (The first runs at 1.41 and 2 lost layers to the failure above.)
  1 stays.
- Head size: 12 heads of 64 beat 24 of 32 by 0.018 (1.0504 against 1.0684, the same code). Heads of 128 are not
  tested: a chain's state would be four times as large and no longer fit a warp's registers, so they need another
  recurrence kernel.
- `kda_floor=-2.5` (the strongest decay per token 0.08 instead of 0.007, and all decays half as fast at the start):
  1.0555, at the upper end of the standard runs. A floor below -5 is not possible with these kernels.
- Decays that start faster (trained layers decay by 0.5 to 0.75 per token, they start near 0.95; a factor on the
  starting rates, tried 27 Nov and removed again): 2 times as fast was ahead by 0.01 for the first 400 steps and ended
  at 1.0584; the runs with 4 and 8 times, ahead by 0.035 at step 300 and behind from step 500, lost layers to the
  failure above (they ran before the fix).

## The corpus
(Since 24 Dec 2026 `DATA` in `src/config.py` is `r23_main_t8192`, the December run's main corpus; give `ctx=8192` with it.)
One corpus was in use from 28 Nov, `mix_v2_tok32k` (28 Nov 2026; then `DATA` in `src/config.py`; the plan the user reviewed:
`plans/mix_v2.md`), on Olivia in `$PROJECT/pretrain/data/mix_v2_tok32k/`: 25.78B training
tokens in 9.07M documents, rows of 4,096 tokens (`ctx` 4096), its own 32,768-id tokenizer.

| Source | What | Training tokens | Copies | Held-out targets |
| --- | --- | ---: | ---: | ---: |
| web | Ultra-FineWeb English (`openbmb/Ultra-FineWeb`, `data/ultrafineweb_en`: the original pages behind Ultra-FineWeb-L3, which is synthetic and has no long documents): documents of at least 3,584 tokens, over 4,097 cut to their first 4,097 (one full row, no end-of-text), the others whole with end-of-text; documents with more than 1% CJK characters dropped; one copy of each document (Ultra-FineWeb repeats many long documents across its files: 5.1M repeats left out). 689 files of 2,048. | 20.000B | 1 | 532k (130 rows) |
| traces | gpt-oss-20b/120b traces of eight Hub sets (perfect-blend, combined-outputs, Infinity-Instruct 20b and 120b, the Nemotron v2 regen, Nemotron-Science-v1, Cascade-2 science, Nemotron-Math-v2) with the looped project's filters (one user turn, finished answer with reasoning, no tools, no harmony markup, English, no GSM8K test question), in mwdf's chat template `<bos><user>q<end_of_turn>\n think <assistant><think>r</think>\n a<end_of_turn>`, at most 4,097 tokens; one trace per question (3.81M), then 58k further answers to reach 5B; general 3.14B, science 0.96B, math 0.86B (17%). | 5.000B | 1 | 261k (207 traces) |
| lesswrong | Every post with its comments (as in mix_v1, whose tokens were decoded back to the exact text) | 0.746B | 3 | 171k (48 threads) |
| scott | Every post and comment of the Scott Alexander corpus (as in mix_v1) | 0.033B | 3 | 96k (64 documents) |

- Held-out: LessWrong + Scott : web : traces are about 1 : 2 : 1 in tokens (the user), and the headline `val_bpb` is the
  loss over all of them together (`held_out_weights` in `stats.json`: each set's share of the held-out targets and
  bytes). No held-out document is among the training documents (exact token sequences; for traces also no held-out
  question), checked by the build. The web rows come from a file no training document comes from.
- Tokenizer: the same kind as mix_v1's (split pattern, the 256 bytes and isolated characters kept, mwdf's 8 control
  tokens and end-of-text at the same ids 32759 to 32767), merges learned anew on 1,000 MB of the new mix in its
  proportions (web 83%, traces 13%, LessWrong 3%, Scott 0.1%). Bytes per token on held-out text, old / new: web 5.05 /
  5.25, LessWrong 5.35 / 5.20, Scott 5.10 / 5.00, traces 2.50 / 3.09.
- Files as before (`train_tokens.bin`, `train_offsets.npy`, `val_tokens.bin`, `val_<source>_tokens.bin` / `_offsets.npy`,
  `tokenizer.json`, `stats.json`, `SHA256SUMS`), plus `train_sources.npy` (each document's source).
- Built on Olivia's CPU nodes (birget was down) by `scripts/mix2_build.py` (`scripts/mix2_job.sh` runs one step: web,
  traces, lwscott, tokenizer, tokenize, merge), in about 4 hours, most of it downloads (~1 TB from the Hub; plain HTTP,
  the xet protocol failed under load); the VPS helped with some web files. The work folder on Olivia was deleted on 5 Dec 2026 (the user approved).
- A micro-batch is 32 rows of 4,096 on a GH200 (88 GB of 95; `micro_tokens`), 16 on birget's A100s. A step of 64 rows
  is 262k tokens, 2.5 times the 64 rows of 1,664 before; the lr rule still counts rows (the user: "do not change other
  learning hps").

### Earlier corpora

Losses on different corpora cannot be compared, except roughly, in bits per byte, on text they share.

| Corpus | Runs | What |
| --- | --- | --- |
| `mix_v1_tok32k` | 26 to 28 Nov | 9.05B tokens: Nemotron-CC web documents cut to 1,665 tokens, LessWrong, the Scott Alexander corpus and mwdf's SFT conversations three times each; a 32,768-id tokenizer; rows of 1,664. Deleted on 28 Nov 2026 (the user: "remove the old tokenizer and old data"). |
| `comma_1b` | 49, before 25 Nov 11:40 | 945M tokens, in another agent's folder on Olivia (`.../pretrain/codex/data/`); deleted on 5 Dec 2026 (the user approved). |
| `nemotron_cc_v1_hq_10b` | 20, 25 Nov 11:40 to 18:50 | The web documents alone: 4.92M documents cut to 2,049 tokens of a first 16,384-id tokenizer, rows of 2,048. |
| `nemotron_cc_v1_hq_10b_tok2` | 25, 25 Nov 18:50 to 26 Nov 15:00 | The same text with a 16,384-id tokenizer fitted to it (4.49 bytes per token). The web number of a run on the mix is the one to hold against these, with care: it is over the first 8.4 KB of each held-out document, not 9.2 KB, and a step of 64 rows was 131,072 tokens (589 KB, 0.445 s on Olivia) against 106,496 now (551 KB, 0.37 s). |

None of these corpora exists any more, nor their build scripts; the code only reads the corpus in use (28 Nov 2026,
the user: "remove all backwards compat. We only use current setup and data from now on"). `results/corpora/<name>/`
keeps the two web-only corpora's tokenizers, held-out rows and statistics, and the runs on all of them are archived
(`results/archive/`, their logs in `results/`).

### mix_v3_tok32k (7 Dec 2026): Kimi traces + synthgen articles + their LessWrong sources, for the next run (not trained on yet)

Built on birget by `scripts/mix3_build.py` (steps `kimi`, `articles`, `raw`, `merge`; the user via master/claude, then the
user: "also merge into it ... the ones the ratsynth are built from. All of those"). Folder
`$BIRGET_ROOT/train/data/mix_v3_tok32k/` (7.7 GB; work files in `data/mix_v3_work/`; its three
train_* files were deleted on birget on 23 Dec 2026 at the user's request: only tokenizer.json and the val_* files are left there; the
8k version `mix_v3_t8192` is on Olivia);
`stats.json` and `SHA256SUMS` also in `results/corpora/mix_v3_tok32k/`. Same format, tokenizer (mix_v2's, 32,768 ids) and
row length (4,096) as mix_v2, so `train.py --data <folder>` takes it as it is. `src/config.py` still defaults to mix_v2.

Inputs (read only): kimi_traces' cleaned Kimi K2.7 set (`$BIRGET_ROOT/traces/cleaned_kimi_sft/`, 806,964
conversations); ratsynth's final article export (`.../ratsynth/synthgen/outputs/corpus/pretrain.jsonl`, 1,299,800 articles,
54,943,055,590 bytes, sha256 0db39dfd...ef61, checked); ratsynth's source documents (`.../ratsynth/synthgen/raw_data/*.jsonl`,
31 sources, 53,359 documents: LessWrong, Alignment Forum, DeepMind, Overcoming Bias, Scott Alexander, gwern, HPMOR, Project
Lawful, ...). Every article's `record_id` is the `id` of its source document (all 47,642 checked).

| | Kimi | articles | raw sources | total |
|---|---|---|---|---|
| read | 806,964 | 1,299,800 | 53,359 | |
| left out (eval contamination) | 2,743 (user turns share a 13-word sequence with GSM8K test / MATH-500) | 4,929 (source text shares one with mix_v2's held-out LessWrong / Scott) | 245 (share one with mix_v2's held-out LessWrong / Scott) | |
| held out | 512 conversations, 1.01M tokens | 561 articles (one each of 561 random source documents), 1.00M tokens | (mix_v2's LessWrong / Scott sets) | |
| left out for the held-out sets | 2,133 (same first user message as a held-out one) | 15,870 (the other articles of the held-out source documents) | 561 (the held-out articles' source documents) | |
| training documents | 801,576 | 1,278,440 | 52,553 | 2,132,569 |
| longer than a row, cut | 82,976 -> 298,340 blocks (1.035B tokens) | 1,042 -> 2,129 blocks | 20,717 -> 78,458 blocks (274M tokens; longest 902k) | |
| training documents + blocks | 1,016,940 | 1,279,527 | 110,294 | 2,406,761 |
| training tokens | 1.460B (35.5%) | 2.326B (56.6%) | 0.325B (7.9%) | 4.111B |

- Kimi format: mwdf's chat template, as mix_v2's traces and the SFT data, with the reasoning of every assistant turn shown:
  `<bos><user>q<end_of_turn>\n think <assistant><think>r</think>\n a<end_of_turn>` and for further turns
  `\n<user>...<end_of_turn>\n think <assistant>...`, then end-of-text. A turn whose reasoning is empty (1,438) is
  `\n<assistant>a<end_of_turn>`. 178 kept conversations name Kimi / Moonshot or another assistant (kept).
- Articles: `<bos>text<eos>` (the field "text", which starts with the title as a Markdown heading).
- Raw sources: `<bos>text<eos>`, text as in SFT v5 (`sft_prep_lw.py`): title, body, then "Comments" and every comment
  depth-first ("Comment:" for a top-level one, "Reply:" for a reply after its parent; deleted ones left out). Once each.
- Long documents: cut into consecutive blocks of 4,096 inputs + 1 target (block k = tokens 4096k to 4096k+4096), neighbours
  share one token, so every target is scored once (what `src/packing.py` would do; the shared tokens are counted twice in
  the totals, 0.3M). A block after the first starts mid-document, without `<bos>`, with empty context.
- One file: all documents and blocks shuffled (seed 0) in `train_tokens.bin` (uint16, 8,222,564,660 bytes),
  `train_offsets.npy` (where each starts), `train_sources.npy` (0 articles, 1 kimi, 2 raw). Rows are not stored: `train.py`
  packs documents into rows of 4,096 at the start of a run (best fit, no document split across rows, the gap at a
  row's end masked). NOT document-masked: train.py gives the model no document boundaries, so a document attends to (and
  KDA carries state from) the documents before it in its row; each starts with `<bos>`. (Only scripts/sft.py masks
  documents; it needs them to start at 16-token boundaries. Corrected 7 Dec 2026: the first report said masked.) One pass = 1,003,563 rows (0.04% padding); with 128 rows per step 7,840 steps.
- Held-out sets: val_kimi (512 conversations), val_articles (561), and mix_v2's copied unchanged (`val_tokens.bin` = web
  rows, the first set; lesswrong, scott, traces). Headline loss by share of the training tokens: articles 0.566, kimi
  0.355, raw 0.079 (on mix_v2's lesswrong 0.077 and scott 0.002 sets, split as raw's Scott Alexander sources to the rest);
  web and traces weight 0. No held-out document is among the training blocks (checked by exact tokens).

### Quick tests for the next run (7 Dec 2026; the user: weight decay 0.3, longer context, an MTP head, an extra loop; 12 GH200-hours)

Five runs of the main model (m1130's settings: lr 2e-3 by the rule, bias_rate 3e-3, lr_mlp_knob 0.5), 1,800 steps of 64
rows on one GH200 each, = 3 epochs of a test corpus: `data/mix_v3s_t4096` (and `mix_v3s_t8192`, the same documents cut for
rows of 8,192), 3.83% of mix_v3's training documents (seed 1), 156.5M tokens, the same held-out documents as mix_v3
(`scripts/mix3_build.py merge --frac 0.03826 --T 4096|8192 --out ...`; on birget and Olivia). Its first held-out set is
val_articles as documents (`val_tokens.bin` + `val_offsets.npy`, new in train.py), mix_v2's web rows are `val_web`.

| run | launch values | job |
|---|---|---|
| base | data=mix_v3s_t4096 total_steps=1800 batch_seqs=64 bias_rate=0.003 eval_n=10 sample_n=0 gpus=1 | 3284320 |
| weight decay 0.3 | + weight_decay=0.3 | 3284321 |
| MTP head | + mtp=1 | 3284322 |
| 4 loops | + loops=4 | 3284324 |
| context 8192 | data=mix_v3s_t8192 ctx=8192 batch_seqs=32 lr=0.0026390 (= the same lr after the batch rule) | 3284325 |

The first five jobs (3283850-3283860, runs m1207_0932xx) failed at their start (0.0 GPU-hours): Olivia's container
(`antiobfbench/containers/sglang-v0.5.10.post1-arm64.sif`, another project's folder) was gone. Pulled again into
`pretrain/tools/containers/` (job 3284317, `apptainer pull --arch arm64 docker://lmsysorg/sglang:v0.5.10.post1`;
`run.sh` points there now); the five relaunched with Slurm dependency afterok on the pull.

Then (the user, 7 Dec ~11:20: "use the A100s ... up to 4x A100, 12 A100 hours ... keep the olivia jobs also up to 8 GH200
hours ... time budget 5 hours"): Olivia's 4-loop job cancelled, the other four capped at 115/115/120/130 minutes (8.0
GH200-hours at most). On birget all five at a smaller scale, 520 steps of 64 rows (8k: 32) = 3 epochs of
`data/mix_v3s2_t4096` / `_t8192` (1.105% of mix_v3's training documents, 45.5M tokens, the same held-out sets), lr by the
rule 0.005024, eval_n 4: m1207_102941 base (GPU 0), m1207_102945 4 loops (GPU 3), m1207_102946 MTP (GPU 4),
m1207_103000 weight decay 0.3 (GPU 5), m1207_103020 context 8192 (after the base run, on its GPU). On the A100: 12.3 / 27.3
/ 12.8 / 12.1 s per step; about 11.6 A100-hours in all, the last done about 15:30.

Results (held-out bits per byte at the end; headline = articles 0.57 / kimi 0.36 / raw 0.08 by training share):

| | Olivia, 1,800 steps (3 epochs of 157M) | vs base | articles | kimi | birget, 520 steps (3 epochs of 45.5M) | vs base | cost per step |
|---|---|---|---|---|---|---|---|
| base | 0.8560 | | 0.8041 | 0.9046 | 1.0354 | | 1 |
| weight decay 0.3 | **0.8382** | **-0.018** | 0.7875 | 0.8835 | 1.0246 | -0.011 | 1.0 |
| context 8192 | 0.8399 | -0.016 | 0.8051 | **0.8445** | 1.0306 | -0.005 (kimi -0.032, articles +0.006) | 1.16 (GH200), 1.12 (A100) |
| MTP head | 0.8424 | -0.014 | 0.7918 | 0.8880 | 1.0283 | -0.007 | 1.10 (GH200), 1.04 (A100) |
| 4 loops | (not run: budget) | | | | 1.0336 | -0.002 | 2.16 (A100; micro-batch halved) |

Weight decay 0.3: behind until about step 1,000, then ahead by more each epoch (-0.007 at 1,440, -0.013 at 1,620, -0.018
at 1,800); final training loss higher (1.69 vs 1.62 nats) and held-out lower: less memorizing (the base's 1.62 against 2.78
held out). Context 8192: all of its gain on the long Kimi conversations (evaluated with 8,192 tokens of context too); behind
early in both runs. MTP: ahead at every evaluation. 4 loops: no gain at equal steps for twice the time. One seed each (runs
of one setting differ by up to 0.01); the subsets are 26 / 90 times smaller than mix_v3, so overfitting is exaggerated.
Used: Olivia 7.17 GH200-hours (the failed starts 0.0), birget about 11.7 A100-hours.

New code (tested on birget, 20-step runs of each: all train and evaluate): `mtp=1` (src/config.py; FastModel._mtp, with
autograd, in chunks of 4,096 positions: the final hidden state and the next token's embedding, RMS-normed and concatenated,
projected to d, a SwiGLU block of width 2d with a residual, RMS-norm, the shared unembedding; loss x mtp_weight 0.3 added;
not trained across sequence boundaries; its three matrices by Muon at the attention rate; the step log has `mtp_loss`);
`launch.py data=<folder>`; train.py's first held-out set may be documents. On the A100: MTP +3% per step, context 8192
+13%, 4 loops 2.2x (its micro-batch halves). Time limits raised by hand (scontrol) for MTP, 4 loops and context 8192.
GPU-hours on Olivia before: 332.99 used.

### The mix_v3 run (7 Dec 2026): 3 epochs of mix_v3, weight decay 0.3, rows of 8,192, MTP head; stops before the decay

The user: "the new kimi + lesswrong. Train for 3 epochs. With wd -> 0.3, 8k context and mtp head. 3 loops. ... make it so
the run stops before learning rate anneal", "Yes 20% decay", lr and machine as proposed; the agentic traces (~500M tokens)
go into the decay later, twice, with replay. Corpus `data/mix_v3_t8192` (mix_v3 cut for rows of 8,192: 2,235,644
documents and blocks, 4.111B tokens; one pass 501,704 rows, 0.03% padding; its first held-out set is val_articles as
documents). Schedule planned for 29,400 steps of 64 rows of 8,192 (524k tokens per step) with decay_frac 0.2; the run stops
after 23,520 steps (3 passes, the end of the constant lr) with a checkpoint there; the decay (5,880 steps, 3.08B tokens)
resumes from it later. lr 0.0026390 by the rule's batch factor for 64 rows = 1.32e-3 (64 rows of 8,192 counted like 128 of
4,096, as in the 8k test). Weight decay 0.3, mtp=1, bias_rate 3e-3, 4 GH200 (sharded), ckpt_n 10, eval_n 20.
Launch values: data=mix_v3_t8192 ctx=8192 batch_seqs=64 lr=0.0026390 weight_decay=0.3 mtp=1 decay_frac=0.2 bias_rate=0.003
total_steps=29400 stop_after=23520 gpus=4 eval_n=20 ckpt_n=10 sample_n=0.

Fixed before it (7 Dec): with several GPUs the MTP head's gradients were not summed (parallel.finish_step summed only what
is not a Muon matrix; the head's matrices are Muon but in no layer); now all-reduced and stepped by every process. Tested on
birget: 2 GPUs, sharded, MTP, rows of 8,192, checkpoint at step 4 and resume: steps 4-7 equal to the run without the break
(0.0007 at most), the GPUs' weights equal. For the decay with other data, train.py's resume needs an explicit option (it
refuses a checkpoint trained on other data).

Split into jobs of 4 hours (7 Dec, 20:50): the single 17-hour job (3287596) waited behind multi-node jobs (Slurm's
estimate: 9 Dec 15:36), so it was cancelled before it ran and replaced by five identical jobs 3289244-3289248, each
`--resume --job_minutes 225`, `--dependency=singleton` (one at a time), time limit 4:00:00. A job stops after the first
step past 225 minutes of its own time, saves `step_<n>.pt` and ends without a "final" log record; the next resumes from the
newest checkpoint; once step 23,520 is saved a further job prints "nothing to do" and exits. The log's "t" restarts in each
job. track.py follows a run whose "job" is such a chain ("a,b,c").

Samples every hour from the second job on (7 Dec, 22:40): the jobs' command lines say `--sample_n 0`, so train.py now
reads `<ckpt_dir>/run_overrides.json` at start (only `sample_n` and `visualization_sample<i>` may be set there); this
run's has `{"sample_n": 17}`: the 8 prompts of the earlier pretraining runs at steps 6,918, 8,647, ... 22,482 (every
1,729 steps, about 61 minutes). A sample point that runs out of memory is skipped with a line in the output.

## Local values (`scripts/local.env`, git-ignored)

The repository is public, so no tracked file holds the cluster account, user name, folder paths or the page host (24 Dec
2026, the user). Documents and logs write placeholders; the code reads the real values from the environment or from
`scripts/local.env` (KEY=VALUE lines, git-ignored, kept on the VPS). A missing value stops a tool with a message naming
the variable.

| Placeholder | Variable | What |
| --- | --- | --- |
| `$ACCOUNT` | `RATMODEL_ACCOUNT` | the Slurm account on Olivia (the cluster project id) |
| `$PROJECT` | `RATMODEL_PROJECT` | this user's folder in Olivia's project area (`/cluster/projects/<id>/<user>`) |
| `$WORK` | `RATMODEL_WORK` | the same in the work area (`/cluster/work/projects/<id>/<user>`) |
| `$BIRGET_DATA` | `RATMODEL_BIRGET_DATA` | this user's folder on birget's `/data` |
| `$BIRGET_ROOT` | `RATMODEL_BIRGET_ROOT` | birget's ratmodel folder (`$BIRGET_DATA/experiments/ratmodel`; the training root is `$BIRGET_ROOT/train`) |
| `$PAGE_HOST` | `RATMODEL_PAGE_HOST` | the tailnet host of the page server (aviz) |
| `$USER` | | the cluster user name, where it occurs alone |

Python reads them with `scripts/local_values.py` (`get`, `expand` for placeholders, `scrub` for text written into tracked
files: `run23/launch_run.py`'s entry in `results/live_runs.json`, `make_runs_index.py`'s `runs.json`); shell scripts
source `scripts/local.sh` (`need NAME...`). `places.py sync` copies `scripts/` with `local.env` to Olivia, so the scripts
that run there (`run.sh`, the build jobs) find it too. `scripts/run.sbatch` has no account line: every caller (launch.py,
`oj`, sft_launch.py, run23/launch_run.py) puts `--account=$ACCOUNT` on the sbatch line, and the one-off CPU build jobs
(`run23/build_*.sh`, `hf_fetch.sh`, `mix2_job.sh`) take `--account` and `--output` on the sbatch line as their comments
show. Code copies made on Olivia before this change (the December run's frozen `run23_code_35a5b43d53`, `claude/`) still
have the literal values and are unchanged. `scripts/pack_logs.py scan` also looks for these values.

## The three machines

**birget and Modal are retired (24 Dec 2026).** On birget the code root `<root>/claude` with its `logs/`, and every
other code copy (`claude_sft*`, `claude_dev6`, `claude_sftdev`, `claude_samples`, `cool`, `mix3`), were deleted with the
user's approval; the 264 log files of `<root>/claude/logs` were checked byte-identical to `run_logs/` in git first, and the
files that existed only in the code copies are in `run_logs/birget_dev/`. Left on birget: `<root>/data`, `<root>/cache`,
`<root>/ckpt` and the frozen backup `experiments/pretrain_claude_backup` (9 Dec). The VPS cannot reach birget any more.
Modal runs started from birget's code copy and its volumes were deleted on 5 Dec. `launch.py on=birget` / `on=modal`
and `places.py sync birget` now stop at once with that message; the code paths for them are kept for the record. The
table and notes below describe the three machines as they were.

| | Olivia | birget | Modal |
| --- | --- | --- | --- |
| `launch.py` | `on=olivia` (default) | `on=birget` | `on=modal` |
| A run is | a Slurm job, queued | a tmux session (`arun`), started at once on GPUs that hold nothing | a container, started at once |
| GPUs | GH200 (96 GB), 1 to 4 of a node | A100 (80 GB), 1 to 8; shared with others | H200 (141 GB), 1 to 8 |
| Costs | GPU-hours of the project | nothing | money |
| 64 rows per step | 0.37 s | 1.1 s | about 0.3 s |
| Root | `$PROJECT/pretrain` | `$BIRGET_ROOT/train` | the image, and two volumes |
| Code, logs | `<root>/claude`, `<root>/claude/logs` | the same (deleted 24 Dec 2026; logs in `run_logs/`) | `/root/moe`; volume `moe-pretrain-runs`, `<run id>/` (both Modal volumes were deleted on 5 Dec 2026, the user approved: `on=modal` fails until they are created again and the corpus uploaded) |
| Corpus | `<root>/data/mix_v2_tok32k` | not yet (birget was down when it was built: to copy) | not yet (volume `moe-pretrain-data`, deleted 5 Dec 2026: to create and upload from birget) |
| Checkpoints | `$WORK/pretrain-claude/ckpt/<run id>/` | `<root>/ckpt/<run id>/` | volume `moe-pretrain-runs`, `<run id>/ckpt/` |
| Software | container `sglang-v0.5.10.post1` (arm64, apptainer; `pretrain/tools/containers/`, since 7 Dec) | venv `sglang` + `nvcc` of `/usr/local/cuda-13.0` | the same container tag (x86) |

What is the same everywhere: `scripts/places.py sync` copies `src/`, `scripts/`, `configs/` and the runs' config
copies to `<root>/claude` (a run on Modal starts from birget's copy, where the Modal login is); the run is
`scripts/run.sh python3 scripts/train.py --config results/<id>.config.json ...`; the corpus is found next to the code;
the step log has the same records. `run.sh` sets the caches, `JOB_T0` (the start of the run's clock) and, on birget,
the GPUs.

The container has torch 2.9.1, flash-attn-4 4.0.0b8, quack-kernels 0.3.9, nvidia-cutlass-dsl 4.4.2 and triton 3.5.1.
birget's venv has the same torch and triton (and later versions of the other two, which do not matter there):

- quack has no GEMM for the A100 ("Gemm Sm80 is not implemented yet") and FlashAttention-4 no backward for it, so
  `FastModel` picks its backends from the GPU: on a GPU older than Hopper the expert layers' grouped products are one
  cuBLAS product per expert (`moe_backend` "torch"), and attention is torch's `scaled_dot_product_attention` with
  autograd (`attn_backend` "sdpa"). The same math; both are also the fp32 test paths, exact against the reference.
- Our CUDA kernels are compiled for the GPU's architecture (`sm_80` there, `sm_90` on the others).
- The first step's loss is the same on Olivia and birget to four decimals (same init, same rows); after that two
  runs drift apart as two runs on one machine do (see Notes).
- A step takes about three times as long as on Olivia, which is the ratio of the GPUs' peak throughput (312 against
  989 TFLOP/s in bf16); 59 GB of the 80 GB are in use at 64 rows per micro-batch.
- Speed there (27 Nov, KDA model, 64 rows): 1,115 ms per step with the experts' SwiGLU in PyTorch, about 1,030 ms since
  it is a CUDA kernel (`swiglu_k` in `moek.cu`, bit-identical to the PyTorch code it replaced: `scripts/check_swiglu.py`).
  The expert layers are still about 60% of a step: per layer 52 ms of which the per-expert products are 34 ms (8 ms
  at the A100's peak). Measured, not built: the 127 routed experts' products as 4 padded batches (`torch.bmm`) take
  3.8 ms instead of 7.8 for the gate/up matrices, plus 1.7 ms to gather the rows into that layout.
- A run on birget writes its output to `logs/<run id>.out`. The tracker removes its tmux session when it has ended.

## Run

```bash
# a run with the main config (2,000 steps of 64 rows of 4,096: about 65 minutes on one GH200, 55 of them training); it shows up on the page
scripts/launch.py                          # configs/main.json as it is now, on Olivia
scripts/launch.py "on birget" on=birget    # on=olivia|birget|modal; birget and modal are retired (24 Dec 2026) and refused
scripts/launch.py "lr 1.8e-3" lr=0.0018    # a row name, then config values that differ from the file
scripts/launch.py "second seed" seed=1     # another random init and training-data order (default 0); the held-out rows stay the same
scripts/launch.py "5,212 steps" steps=5212 # N steps instead of the config's total_steps; runs of the same step count see the same data
scripts/launch.py "bs 512, 4 GPUs" batch_seqs=512 gpus=4      # 4 GPUs of one machine share every step's rows
scripts/launch.py "on Modal" on=modal gpus=4 batch_seqs=512 micro_seqs=128 steps=6000 ckpt_n=10      # costs money
# the page only updates while the tracker runs; start it again if `arun ls` no longer lists it
arun start moe-track --local -- 'python3 -u /root/agents/projects/ratmodel/pretrain_and_sft/scripts/track.py'
# the page's row list (names, hidden and deleted rows, colours) is kept on the VPS by a second permanent run
arun start moe-page-state --local -- 'python3 -u /root/agents/projects/ratmodel/pretrain_and_sft/scripts/page_state.py'

# tests, which stay off the page. On Olivia: copy the code, one GPU job, print its output
scripts/oj <jobname> <minutes> python3 scripts/check.py small                          # gradients vs reference (exact, fp32)
scripts/oj <jobname> <minutes> python3 scripts/check.py real                           # the real widths, the GPU's backends
scripts/oj <jobname> 14 scripts/check_all.sh                                           # every GPU check in one job (4 minutes)
scripts/oj <jobname> <minutes> python3 scripts/train.py --config configs/main.json --stop_after 20 --profile   # throughput + time breakdown
# on birget the same without a queue (retired 24 Dec 2026: kept for the record)
python3 scripts/places.py sync birget
arun start <name> -d $BIRGET_ROOT/train/claude -- 'scripts/run.sh python3 scripts/check.py small'
# on Modal (from birget's copy; <modal> is $BIRGET_DATA/system/venvs/mwdf-py311/bin/modal)
ssh birget 'cd $BIRGET_ROOT/train/claude && MOE_GPU=H200:1 <modal> run scripts/modal_app.py --run-id test1 --corpus mix_v2_tok32k --train-args "--config configs/main.json total_steps=40 warmup_steps=4" --wait'
```

Config overrides are `key=value` (e.g. `micro_seqs=32 lr=3e-4`) and may change any value, fixed ones included, for
that one run; model switches are `--set name=value` (`train.py` only). `launch.py` keeps a copy of the config for each
run (`results/<id>.config.json`), so editing the main config does not change a run that is still queued.

The loss is logged in bits per UTF-8 byte as well as nats per token (padding is masked), and every step's time since
the run started is logged, which the page's time axis shows. A long run can be split over jobs:
`--ckpt_dir <dir> --resume` continues from the newest checkpoint there, and a job that ends early (`--stop_after N` or
`--minutes M`) writes one.

The page's table has one row per run: its name and state, the training loss over the last 100 steps, the final
held-out loss, tokens, steps, job time and when it was submitted. Two lists above the table filter the table and the
charts by training data and by run length; the choice is kept per device. Everything else about a run is in its
Config window, including the machine it ran on.

Every 25 steps (`--track_every`) a run with a log also writes a `mix` record: for every block attention residual, the
mean and the spread over tokens of the logit and of the softmax weight of each of its sources, each source's share of
the mixed vector, and the attention scale of every head. It is read from what the mix kernel already keeps of the
step's last micro-batch, so it costs no extra forward pass. The row's "Attnres" window on the page shows it.

`eval_n`, `ckpt_n` and `sample_n` in the config's "run" section each give a number of evenly spaced points of the run,
the last one at its end: 0 is never, 1 at the end only, 2 in the middle and at the end, and so on. `eval_n` (1): the
held-out loss, an `eval` record in the step log each time; the one at the end is the run's held-out loss on the page.
`ckpt_n` (0): a checkpoint, `step_<steps done>.pt` (about 9 GB). `sample_n` (6): completions of
`visualization_sample1..8`, up to 256 new tokens each (a completion ends early at end-of-text), once greedy and once
sampled at temperature 0.8 with random numbers that are the same at every point of every run. A prompt may write out
control tokens, so samples 5 to 8 are conversations in mwdf's chat template: a question ending in `<assistant>` for an
answer without reasoning, in ` think <assistant><think>` for one with. They go to the run's output and to the step log
(`sample` records), and a row's "Samples" window on the page shows them. The time of all three is kept off the run's
clock (64 s per sample point on Olivia).

### Several GPUs (`gpus=N`)

`gpus=N` (`train.py --gpus N`) runs one process per GPU on one machine. `batch_seqs` stays the rows of a whole step:
each GPU runs `batch_seqs / N` of them (in micro-batches of at most `micro_seqs`), the gradients, expert counts and
loss are summed over the GPUs, and every process makes the same optimizer step. The first process alone logs,
evaluates, samples and writes checkpoints. It is the same training as on one GPU with the same `batch_seqs`: the first
eight steps agree to four digits of the loss, after which the runs drift apart as two single-GPU runs do.
Measured on Olivia at 512 rows of 2,048 tokens per step: 2.90 s per step on one GPU, 0.82 s on four (the sum of the
5.5 GB of gradients takes 0.04 s). At 64 rows per step two GPUs give 0.30 s against 0.43 s: little gain, as the
optimizer step and the sum do not shrink. On Modal, 4 H200 at 512 rows (128 per GPU in one micro-batch): 0.71 s.
Since 30 Nov the optimizer step is sharded (`train.py --shard 1`, the default; `--shard 0` the old way): every layer
has one owner GPU (layers split evenly, in order). The gradient of its Muon matrices (experts, attention or KDA
projections, W_o, router) is summed into the owner alone (NCCL reduce), started as soon as the last micro-batch's
backward is through the layer's first pass (`FastModel.layer_done`), so it overlaps the rest of the backward; the owner
steps those matrices, then every owner sends its layers' new fp32 weights to all (broadcast). Adam parameters, counts
and loss are summed and stepped everywhere as before. The Muon momentum of a layer lives on its owner (gathered for
checkpoints). Same arithmetic, so the GPUs stay equal (no resyncs; the nondeterminism below no longer splits them).
Measured on 4 GH200, 128 rows, the looped default (30 Nov): 1.86 s per step without, 1.79 s with it; with the KDA
recomputation (16 rows per micro-batch instead of 8) 1.72 s without, 1.68 s with it (16.3% MFU per GPU). 40 steps
sharded against unsharded: losses equal to 1e-4; a checkpoint at step 18 and resume against one run straight through:
equal to 1e-4.
A whole free node is rare when Olivia is busy, and Slurm can hand out fewer GPUs than `--gpus=N` asks for: job 3180254
(26 Nov, 4 asked for) started at once on a node with 2 free GPUs, and `train.py` stopped in its first second. The
launcher has asked with `--gpus-per-node=N` as well since then (not yet seen to help); a one-GPU job is the safe
choice. Several GPUs on birget are not tested yet.

### Modal

(Retired 24 Dec 2026 with birget, see "The three machines".)
`launch.py on=modal` runs `modal run --detach scripts/modal_app.py` on birget (the `modal` of the venv `mwdf-py311`).
The container copies the corpus from its volume to its own disk, runs `train.py` and commits the run's volume every
30 s; the tracker reads the run through birget (`scripts/modal_fetch.py`) every 20 s.

A run on Modal can lose its container. On 26 Nov the workspace reached its spend limit 2.4 hours into a run: Modal
stopped the container and started nothing more; a new `modal run` then answers "Workspace has exceeded its spend
limit". Only the owner can raise that limit. Modal may also take a container away for its own reasons and then starts
the call again by itself. For both cases `modal_app.py` always passes `--resume`, so a run that starts again goes on
from its newest checkpoint (from step 0 if it has none: give long runs a `ckpt_n`). The steps since that checkpoint
are then in the log twice: the page builder counts the later records. While Modal still has the call but no
container works on it, the row on the page says "queued".
To go on with a stopped run under the same run id (its row and log go on): the same `modal run --detach` command
again on birget, with the same `--run-id`, `--train-args` and `--resume-from`; put the call id it prints in the run's
`call` in `results/live_runs.json`, and restart the tracker (it has stopped following the run).

### Continuing from a checkpoint (`resume=`), and one row for several attempts

`resume=<run id>@<step>` starts a new run from a checkpoint of an earlier run, e.g. to train longer with another
schedule. Give the same model settings; `total_steps` is the length of the whole run, the steps before the checkpoint
included, so the lr of that length (`steps_horizon`) and its schedule apply from the checkpoint on. The checkpoint is
copied (or linked) into the new run's folder, and the new log starts with the earlier run's records up to that step,
so the row on the page shows the whole history and its clock goes on from there. The checkpoint must be where the new
run goes (the table above). To take one from Modal to another machine, copy it there first:
`ssh birget "cd $BIRGET_ROOT/train/claude && <venv python> scripts/modal_fetch.py --file <run id>/ckpt/step_<n>.pt" | ssh olivia "cat > <that path>"`
(8.6 GB, about 15 minutes). The data order of a seed does not depend on the run's length, so the new run goes on with
rows the model has not seen. The length of the cool-down is `decay_frac` times `total_steps` (a fixed value: give it
on the command line for such a run).

## SFT (`scripts/sft.py`, since 30 Nov 2026)

Fine-tuning a pretraining checkpoint on chat conversations (the user: "a sft trainer that works on birget ... uses the
same optimizer setup as the pretrainer ... mwdf dataset v8, but with identity samples dropped"). The script's docstring
has the details; in short:
- Model, optimizer (Muon / Adam with the run's knobs, the router's selection bias at the run's `bias_rate`) and the lr
  schedule are train.py's; the weights come from the checkpoint, the optimizer state does not (fresh momentum). lr is
  `--lr_factor` times the pretraining run's peak lr moved to the SFT batch by its `batch_horizon` rule
  (10-hour run: 1.54e-3 at 128 rows; 8 rows: x 0.33).
- Data: mwdf's SFT v8 (`sft_train.jsonl`, 146,030 conversations; on birget copied to
  `experiments/ratmodel/train/data/mwdf_sft_v8/`, mwdf's folder is only read). Identity conversations are left out with mwdf's
  own rule (`is_identity_row`, the `source` patterns: 12,130). Rendered in mwdf's chat template, which the pretraining
  traces use too; checked against mwdf's `chat_template._segments` on 3,300 conversations, text and trained spans equal
  (scratchpad `sft_render_check.py`). Each epoch draws anew which answers show their reasoning (hidden with probability
  0.3, as mwdf) and packs the conversations into rows of 4,097 tokens (none is cut; 99.4% of positions used). Loss only
  on the assistant turns (`<assistant>` excluded, through `<end_of_turn>`), per trained token. 1 in 100 conversations
  (by id) held out. 2 epochs: 15,066 rows, 1,883 steps of 8 rows; 58.7% of positions are trained.
- Every `--eval_every` steps and at step 0: the held-out conversations' loss, the pretraining corpus's held-out loss
  (train.py's, with its weights: how much is forgotten) and completions of 24 prompts (the run's 8, 8 more, mwdf's 4
  in both modes), greedy and sampled, by the bf16 fast model over the whole sequence per new token (all at once: ~2 min
  on an A100). The pretraining held-out files and the tokenizer are on birget in `data/mix_v2_tok32k/` (only those).
- The page: `sweeps_ablations_plots/sft/` (link "SFT runs" on the main page), built by `scripts/make_sft_page.py`
  from the logs of the runs listed in `results/sft_runs.json`; `scripts/track.py` copies those logs from birget to
  `results/sft/` while a run's session is going and republishes. To show a new SFT run, add it to that list.
- Speed: one A100, 8 rows per step, 2.2 s per step, 9.8% MFU (10.8% counting the unembedding; 5.7% counting only the
  trained tokens).
- Test (30 Nov, 200 steps from the 10-hour run's step 18,000, lr factors 0.1 and 0.3): stable; the experts' load starts
  at 5 to 21 times the mean in every layer (the new data: before any step) and is back at ~2.4 (pretraining's level) by
  step 100; SFT held-out loss 1.877 -> 1.197 (0.1) / 1.053 (0.3); pretraining held-out 0.698 -> 0.722 / 0.736 bits per byte.

### SFT v2 (30 Nov 2026): mwdf + Kimi + pretraining replay, conversations masked

The user's mix: mwdf v8 without identity and without procedural arithmetic (x2), Kimi K2.7 perfectblend
(`cm00cm/kimi-k2.7-open-perfectblend-regenerated`: all multi-turn + 100k single-turn spread over its sources, cut at turn
boundaries to 4,096 tokens, self-identification removed, decontaminated against GSM8K test, MATH-500 and the pretraining
held-out questions, the most verbose dropped until 200M tokens) and 10% replay of pretraining data not reached by the
run (60% web, 20% LessWrong + Scott, 20% gpt-oss traces). Only the last assistant turn may show its reasoning (p 0.7).
Built once by `scripts/sft_prep.py` (CPU, no torch) into `train.npz`, `val_mwdf.npz`, `val_kimi.npz`, `stats.json`:
69,527 rows of 4,097, 403,823 documents, 233.1M trained tokens. On Olivia `$WORK/sft_data/mix1`,
on birget `experiments/ratmodel/train/data/sft_mix1` (sha256 equal; both deleted 5 Dec 2026).
- Documents within a row are masked (`FastModel.docs`): each starts at a 16-token chunk; the KDA kernels take reset flags
  per chunk (`rs`: state, its gradient and the conv history cut at a document's start), attention is FlashAttention-4
  varlen on GH200 and flex attention (torch.compile) elsewhere. `scripts/check_docs.py` (in check_all.sh): the KDA kernels
  packed vs one document per row exact; the model's gradients within bf16 RoPE rounding (bound 3e-2 and a tenth of the
  unmasked difference).
- `scripts/sft.py` v2: `--data` (the prep's folder), `--gpus N` (parallel.py, sharded optimizer), 32 rows per step,
  lr factor 0.1 by the rule (8.35e-5), warmup 150, last 50% decayed, 1 pass (2,172 steps), evaluation every 200 steps,
  checkpoints at 50/70/85/100%. v1 (mwdf only, epochs): scratchpad `sft_v1_main.py` and birget `claude_sft/`.
- Run `sft2b_lr01` (birget, GPUs 0 and 3, from the 10-hour run's step 20,000; logs `claude_sft2/logs/`, checkpoints
  `ckpt/sft2b_lr01/sft_step_{1086,1520,1846,2172}.pt`, deleted on 5 Dec 2026): 3.51 s per step, 12.4% MFU per GPU (13.6% with the unembedding).
  Held-out at the end: mwdf 0.812 (v1 0.1x after 2 epochs: 0.823), Kimi 1.432 nats per trained token; pretraining
  held-out 0.6966 bits per byte (from 0.6860; v1 0.749). Expert load ~2.3x throughout.

### SFT v3 (1 Dec 2026): v2 + lwsynthgen

The user's mix (`scripts/sft_prep_lw.py`, birget `experiments/ratmodel/train/data/sft_mix2` (deleted 5 Dec 2026)): (SFT mix 1 + lwsynthgen's
dialogues) twice, all of lwsynthgen's generated articles once, and lwsynthgen's raw corpus at 10% of the tokens (all of
Project Lawful, HPMOR and Scott Alexander: scott_acx/ssc/lesswrong/squid314 + unsong; the rest random documents of the
other sources). lwsynthgen was snapshotted on 1 Dec 12:20 (14,804 dialogues, 14,109 articles; generation still running) into
`data/lwsynthgen_snap_1dec` (deleted 5 Dec 2026). Dialogues: mwdf's template, user/assistant alternating, loss on assistant turns. Documents
sharing a 13-word sequence with mix_v2's held-out LessWrong/Scott are left out (103 dialogues, 103 articles, 146 raw, of
them 69 of the all-of sources). Mix 1's rows are repeated as they are (its replay too: the corpus is not on birget).
170,217 rows: mix 1 562.6M tokens, dialogues 35.1M, articles 20.9M, raw 68.8M (10.0%). New held-out sets val_lwdial,
val_lwraw (sft.py now evaluates every val_*.npz; the conversation loss stays mwdf + Kimi).
Run `sft3_lw` (birget GPUs 0-3, `scripts/sft3_birget.sh`, code `experiments/ratmodel/train/claude_sft3`): from step 20,000,
64 rows per step (16 per GPU, micro-batches of 8), lr 1.02e-4 by the rule, 2,659 steps, 3.46 s per step, 12.6% MFU.
Result (results/sft3_eval/): held-out at the end mwdf 0.748 (v2 0.812), Kimi 1.402 (1.432), lwdial 3.050 (v2 3.580, base
4.157), lwraw 2.769 (v2 2.853, base 2.831); pretraining 0.6972 bits per byte (v2 0.6966): web 0.6674 (0.6636) worse,
LessWrong 0.8900 (0.8930) and Scott 0.9504 (0.9608) better. GSM8K (256, temperature 1, as for v2): last plain 19.5% (v2 16.4%),
think 18.8% (15.2%); average of the last three plain 16.8% (12.9%), think 19.1% (17.6%); paired over the four, 112 questions
right only in v3 against 81 only in v2. Samples (v23_samples.json): still "ChatGPT by OpenAI" and "yes, I have hands";
LessWrong concepts a little closer (beliefs paying rent, Moloch), the orthogonality thesis and HPMOR's Harry still wrong.

### SFT v4 (1 Dec 2026): more LessWrong, the core three times

The user's plan: the core (mwdf + Kimi + replay) three times, lwsynthgen's dialogues three times, all its articles, LessWrong
comment threads twice, the raw corpus at 10% (Scott / Project Lawful / HPMOR twice). Data: birget `data/sft_mix3`, built from
`data/sft_mix3_core` (both deleted 5 Dec 2026) (Olivia `sft_prep.py --copies 3`: every copy its own renders and its own replay pieces, job 3232997)
and the final lwsynthgen snapshot `data/lwsynthgen_snap_final` by `sft_prep_lw.py --mix1_copies 1 --dial_copies 3
--allof_copies 2 --thread_copies 2`. Threads: for every post and top-level comment with a reply, the longest reply chain;
first user turn = title + the post's first 256 tokens (not trained) + the comment, then replies alternate assistant/user;
chains with a comment below 0 karma left out (9,167); 94,717 for training, 877 held out (val_lwthread: the threads of
val_lwraw's held-out posts). val_mwdf / val_kimi are mix 1's, val_lwdial / val_lwraw v3's (comparable curves).

| Source | Unique | v3: times seen | v4: times seen | Tokens in v4 |
|---|---|---|---|---|
| mwdf v8 (no identity, no procedural arithmetic) | 26.6M | 4 (2 renders x 2) | 6 (each its own render) | 159.5M |
| Kimi perfectblend | 200M | 2 (same rows) | 3 (each its own render) | 600.0M |
| Pretraining replay | 28M per copy | 2 (same 28M) | 1 each, 84.4M distinct | 84.4M |
| lwsynthgen dialogues | 14,553 -> 22,368 (bigger) | 2 | 3 | 83.2M |
| lwsynthgen articles | 14,006 -> 43,033 (bigger) | 1 | 1 | 53.1M |
| Raw: Scott, Project Lawful, HPMOR | 13.5M | 1 | 2 | 27.1M |
| Raw: other 24 sources | ~370M | ~0.15 | ~0.26 (sampled) | 96.8M |
| LessWrong threads (new) | 94,717, 66.9M | - | 2 | 133.8M |
| Total | | 687M, 2,659 steps | | 1,181M, 4,797 steps |

Samples (src/sft_prompts.py, read by sft.py and the page): no greedy completions any more (one sampled per prompt), the
arithmetic and plain-text prompts left out but the count, 8 on the rationalist + AI safety corpus added; the SFT page shows
these prompts only, sampled only, for every run. Run `sft4_lw` (birget GPUs 0-3, `scripts/sft4_birget.sh`, code
`claude_sft4`): lr 8.03e-5 by the rule (longer run), 3.44 s per step, 12.6% MFU.

Results (finished 1 Dec 23:33 birget time, 3,408 ms per step, 12.7% MFU; evaluation in results/sft4_eval/, the same
protocol as v3: GSM8K first 256 test problems, temperature 1, last checkpoint and the average of the last three):

| | base | v3 | v4 |
|---|---|---|---|
| mwdf held-out (nats/trained token) | 1.686 | 0.748 | 0.726 |
| Kimi | 1.753 | 1.402 | 1.391 |
| lwdial | 4.157 | 3.050 | 2.986 |
| lwraw | 2.831 | 2.769 | 2.747 |
| lwthread (new) | 3.440 | 3.276 | 3.086 |
| pretraining held-out (bits/byte) | 0.6860 | 0.6972 | 0.6951 |
| GSM8K last plain / think | | 19.5% / 18.8% | 19.1% / 23.8% |
| GSM8K avg3 plain / think | | 16.8% / 19.1% | 18.0% / 17.6% |

GSM8K paired over the four cells: 97 right only in v4, 86 only in v3 (z 0.8): no real difference. mwdf flattened from
step ~3,800 (0.728 -> 0.726), the others fell to the end. Samples: still "ChatGPT by OpenAI" and "yes, I have hands";
orthogonality thesis, HPMOR's Harry and dath ilan still wrong; Goodhart, instrumental convergence and a steelman of not
building AGI read better.

### SFT v5 (2 Dec 2026): all the articles, all the raw corpus, threads four times, a Kimi reasoning pass

The user: "all the new lw articles and all the data ... and also the reasoning traces extra pass" (the reasoning traces:
Kimi's), "4x passes on lw threads", articles "take now". As v4, but:
- core (scripts/sft_prep.py --copies 3 --kimi_think_extra 1, Olivia job 3236870, data/sft_mix5_core): Kimi 3x plus one
  more pass with the last turn's reasoning always shown (208M tokens, 147.6k of the conversations with reasoning; the
  others' reasoning would not fit a row), mwdf 6x, replay 107.5M distinct (10% of the core, as before): 1,075M tokens;
- lwsynthgen snapshot data/lwsynthgen_snap_2dec (deleted 5 Dec 2026; 2 Dec 00:37; Haiku was still generating): 70,981 articles (79.6M
  tokens, once), the same 22,738 dialogues (x3, 83.2M), raw_data unchanged (hard links to snap_final's);
- LessWrong threads x4 (267.7M); raw corpus all once (scripts/sft_prep_lw.py --raw_all: 311.96M tokens of the other
  sources, but the 1-in-100 held out and 173 overlapping documents) plus Scott / Project Lawful / HPMOR x2 (27.1M): 339.0M;
- 457,019 rows, 1,845M tokens, 7,141 steps; held-out files as v4 (data/sft_mix5/own_val/: its own renders).

Result (2 Dec 2026, finished 17:29, 6.8 h; results/sft5_eval/). Held out after the last step (the same held-out sets as v4):

| | mwdf | Kimi | lwdial | lwraw | lwthread | pretraining (bits per byte) |
|---|---|---|---|---|---|---|
| v4 | 0.7258 | 1.3913 | 2.9861 | 2.7468 | 3.0863 | 0.6951 |
| v5 | 0.7363 | 1.3887 | 2.9856 | **2.6939** | 3.0815 | **0.6943** |

lwraw clearly better (passed v4's end at step 2,400 of 7,140); Kimi, lwdial, lwthread equal; mwdf 0.01 worse (smaller share of
the mix; flat at 0.736-0.740 over the last 1,400 steps). GSM8K (256 problems, temperature 1): last plain 16.0%, think 24.2%;
avg3 (steps 4998, 6069, 7140) plain 19.5%, think 28.1% (v4: 19.1 / 23.8 / 18.0 / 17.6). Pooled over the four settings v5 225 vs
v4 201 of 1,024; paired, 121 right only in v5 against 97 only in v4 (sign test p 0.12): a small gain at most. Samples
(v4 vs v5 greedy, results/sft5_eval/v5_samples.json): still "ChatGPT by OpenAI", still "has hands", orthogonality thesis
still linear algebra, HPMOR's Harry still wrong, "beliefs pay rent" still investments; better stories and steelman (now leads with
superintelligence risk); the p(doom) answer got worse ("below 10^-40").

Deleted on 6 Dec 2026 (the user): the SFT v5 data (birget data/sft_mix5, sft_mix5_core), the lwsynthgen snapshot, mwdf_sft_v8 and
Olivia's sft_data/ (kimi_pb, mix5_core). Only the checkpoints ckpt/sft5_lw and ckpt/m1130_005049 are left on birget.

## 20 layers (22 Dec 2026): kernels, expert sharding, MFU

The user asked how high MFU gets on Olivia with d_model 1,280, 20 layers, layers 5-14 run 3 times (40 layer passes), experts
of 320. No corpus was built and no run started; benchmark steps only (scripts/bench20/, outputs in results/bench20/).

- Kernels: the depth mixes at d 1,280 use mix_fwd3_k / mix_bwd3_k with five warps per row and one group per block (two groups
  of 320 threads ran out of registers at 9 sources); the KDA kernels around the recurrence K<40, 128>; SwiGLU forward and
  backward at h 320 (the [R, h] rows in 2-element vectors: Lay V = 2 is now a real 32-bit path); the query-side gate at
  d 1,280. 10 query heads on 2 key/value heads (`kv_ratio=5`, as the 16-layer model's 2). Checks: check_mix (d 1,280, 1-17
  sources), check_kda (d 1,280), check_swiglu (h 320), `check.py real w20` (expert gradients exact; the later comparisons
  run out of memory on one GH200 at this width), scripts/bench20/qtest.py (quack's grouped products at h 320 against PyTorch).
- Expert sharding (`train.py --shard 2`): with the whole model in every GPU the 20-layer model needs 12 bytes per parameter
  (fp32 master and gradients, bf16 copy and momentum), 77 GB of a GH200's 96. With --shard 2 the experts' fp32 master weights
  and Muon momentum live only on the layer's owner; it writes the new weights into its bf16 copy, which gather broadcasts
  (half the bytes); checkpoints gather the whole experts (parallel.expert_full), the sampler and diag read the bf16 copies.
  Static memory per GPU: 20 layers 50.7 GB instead of 79.0, 16 layers 26.5 instead of 41.0. Test (scripts/bench20/shardtest.sh, 2 GPUs): a resumed run
  repeats the steps of the uninterrupted one; --shard 1 resumed from the same checkpoint agrees to 4e-4.
- Speed, one job, 4 GH200, rows of 8,192, MTP, sharded (MFU by active parameters, all passes; attention and MTP not counted):

| model | rows/step | micro | ms/step | tokens/s | MFU | peak GB |
|---|---|---|---|---|---|---|
| 16 layers | 64 | 8 | 2,093 | 250.5k | 13.1% | 82.8 |
| 16 layers | 128 | 8 | 4,032 | 260.0k | 13.6% | 83.0 |
| 20 layers | 64 | 4 | 4,054 | 129.3k | 13.1% | 93.1 |
| 20 layers | 128 | 4 | 7,947 | 132.0k | 13.3% | 93.2 |
| 20 layers | 64 | 2 | 5,638 | 93.0k | 9.4% | 83.2 |

  Micro-batches of 8 rows do not fit (also not with 64 experts, the memory expert parallelism would leave): the activations
  are 10.6 GB per row of 8,192 at 40 layer passes. At 32k context (1 row per micro-batch) MFU is 6.3% (16 layers with the
  cooldown's settings 7.2%). Where the time goes (profile, 20 layers, 64 rows): KDA recurrence 30.5% (backward 17.4,
  forward 13.1), depth-mix backward 8.6%, expert products ~25%, MTP head 4.3%. The recurrence is latency-bound: a pass costs
  ~5 ms whether it has 40 chains (4 rows x 10 heads) or 64, so more rows per micro-batch is what would lower its share.

## The December run (23 Dec 2026): 20 layers, 288 GPU-hours (plans/run_dec23.md)

The user approved the plan of master/claude on 23 Dec ("Ok to start now"). Model: 20 layers, width 1,280, layers 5-14 run
3 times (40 passes), 256 experts of 320 (top 8, one always on), 10 query heads on 2 key/value heads (`kv_ratio=5`), MTP
head; 666.5M flop parameters, 6.43B in all.

**Code.** The Codex agent's fast path for this model at 8k (`../cdx_pretrain_and_sft`, FAST20.md / TUNE.md; 23.1% MFU at
128 rows) is merged (`fast20=1`, needs `--shard 2`, micro-batch 4, `kda_segments=-1`; its checks in scripts/tune/). fast20
refuses document masking (it has no document-reset attention or KDA resets), so the main phase runs without it, with
RoPE base 1e6 from step 0; the cooldown and SFT use the original path (`fast20=0`, `--shard 3`, micro-batch 2,
`recompute_qkv=1 recompute_moe=14`, `doc_mask=1`), 13.35% MFU at 32k in the Codex agent's study. New in this folder for the
run: `train_repeats.npy` (a document's passes in one corpus; src/packing.py `spread_order` puts copy j of a document with k
passes at a random point of the j-th k-th of the phase, so every source is spread over the whole phase and copies lie
apart), a packing cache (`<corpus>/pack_cache/`), `--ckpt_keep` / `--ckpt_protect`, `--phase_continues`, config
`lr_start` (SFT goes on from 0.1 to 0.01 of the peak), scripts/run23/ (corpus build, phase runner, launcher, page).

**Corpora** (scripts/run23/build.py, on an Olivia CPU node from the Hugging Face dataset `Ambulare/ratmodel`, downloaded by
scripts/run23/hf_fetch.sh with sha256 checks; mix_v3's tokenizer):

| Corpus | Rows | Content | Tokens | Steps |
|---|---|---|---:|---:|
| `r23_main_t8192` | 128 x 8,192 | articles 6.995B x3, raw 0.807B x4, code/maths 3.975B x2, Kimi 1.460B x2, agentic 1.834B x2 | 15.07B unique, 38.75B with passes | 36,943 |
| `r23_cool_t32768` | 32 x 32,768 | articles 2.5B (high-priority sources, a cap per source), all raw, code/maths top 0.65B by score (per set, in proportion), Kimi 0.45B, agentic 1.4B, dialogues 0.028B x3 | 5.83B unique, 5.89B with passes | 5,631 |
| `r23_sft_t32768` | 32 x 32,768 | successful agentic traces 1.3B (loss on assistant turns), replay on all tokens: articles 0.2B, raw 0.15B, code 0.05B, Kimi 0.1B | 1.80B | 1,719 |

Formats as in the last run: articles and code `<bos>text<eos>`; raw title, body, "Comments", comments depth-first; Kimi in
mwdf's chat template with every turn's reasoning; agentic traces in the cooldown's tool format. Left out of all three:
the 2,885 held-out raw documents and the 27,404 articles written from them; the 661 raw documents sharing a 13-word
sequence with mix_v2's held-out LessWrong / Scott and their articles; mix_v3's 561 held-out articles (all found in the
export) with every article and raw document of their sources (54,983 articles left out in all). The Hugging Face Kimi and
agentic exports already exclude the last run's held-out conversations and traces (no hash matches). Held-out sets,
identical in all three corpora: articles (first), kimi, lesswrong, scott, web, traces (mix_v3's), agentic and
agentic_asst (cool_v1's / sft_v1's), raw (new: 670 held-out raw documents of at most 16,384 tokens, 1.5M tokens) and code
(new: 1.0M tokens). The headline weighs articles, kimi, raw, code and agentic (SFT: agentic_asst) by their share of the
phase's trained tokens. Raw renders to 837M tokens (the plan's 819M counts without our comment headers). The 22,738
dialogues came to Hugging Face after the main corpus was built: they are in the cooldown only (3 passes; 1,097 left out by
the same source rule: 447 from held-out sources, 650 from the other dropped sources), not in SFT.

Sources of a rebuild (24 Dec 2026): the tokenizer is `pretrain/tokenizer/tokenizer.json` (sha256 1077325f..., the
corpora's own); the six published held-out sets (articles, kimi, web, lesswrong, scott, traces) come from the Hub's
`heldout_tokenized/` (commit 7ca49cf7; in `hf_files.tsv`, so `hf_fetch.sh` downloads them; `build.py --heldout`). The two
agentic sets are not published (3 of their 133 traces hold the client IP address of the machine that ran the web-agent
episodes): `build.py` takes them from `cool_v1_t32768` / `sft_v1_t32768` on Olivia, or `--agentic_heldout <folder>` (any
r23_* corpus holds both). `build.py heldout` only copies the held-out sets and prints their sha256; tested 24 Dec: all 17
files equal to the r23 corpora's, and `ref` from these sources gives a `ref.npz` equal to the one the run's corpora were
built with. The corpora's `stats.json` and `SHA256SUMS`: `results/corpora/r23_*/`.

**Schedule.** Peak lr 1.50e-3 by the batch rule (`lr=0.0026390` at 128 rows of 8,192 = 256 rows of 4,096, steps_horizon
over the 42,574 steps of main + cooldown), 100 warm-up steps, constant to step 31,402 (85% of the main phase), then linear
to 0.1 of the peak at step 42,574 (0.55 at the switch to 32k). SFT (prepared, not started): 0.1 -> 0.01 over 1,719 steps,
optimizer state carried over. Weight decay 0.3, bias_rate 3e-3, MTP weight 0.3.

**Mechanics.** scripts/run23/launch_run.py: the code frozen at a commit (Olivia `pretrain/run23_code_<commit>`), the
phases in `<ckpt dir>/phases.json`, a chain of 4-hour Slurm jobs (singleton) each running scripts/run23/phase.py, which
resumes from the newest checkpoint and runs the main or the cooldown phase (and goes on into the cooldown in the same
job when the main phase ends inside it). Checkpoints about every 790 steps (newest 3 kept, plus the main phase's last),
evaluations and samples (the last run's 8 prompts) about every 1,570 steps, a record every step. Page: aviz `run_dec23`
(scripts/run23/page.py, rebuilt by track.py about every 20 s; GPU-hours from sacct every 5 minutes).

## Where the logs are, and what must not be deleted

The step logs and the page are the record of every run. They are kept in these places:

| Place | What |
| --- | --- |
| Olivia, `<root>/claude/logs/` | The original step logs (`<id>.jsonl`), summaries and outputs (`slurm-<job>.out`, `<id>.out`) of the runs there. The code copy never touches this folder. |
| birget, `<root>/claude/logs/` | Deleted on 24 Dec 2026 (the user approved), after its 264 files were checked byte-identical to `run_logs/` in git. |
| Modal, volume `moe-pretrain-runs` | For a run with `on=modal`: its original step log, output and checkpoints (`<run id>/`). Deleted on 5 Dec 2026 (the user approved) with the two old runs m1125_222458, m1126_001245 on it. |
| VPS, `results/` and `logs/` | `results/`: the logs the page is built from, `live_runs.json` (the list of runs on the page) and each run's config copy. `logs/`: a copy of the `logs/` folders of Olivia (and of birget's, until 9 Dec). |
| birget, `$BIRGET_DATA/experiments/pretrain_claude_backup/` | Frozen since 9 Dec 2026 (the VPS cannot reach birget). `current/`: a copy of this whole folder then. `versions/<time>/`: the previous version of every file a backup replaced or that was removed here. |
| Git, `run_logs/` | Compressed copies (`.xz`) of `results/` and `logs/` with `SHA256SUMS`, made by `scripts/pack_logs.py`; `run_logs/RUNS.md`: every run by question and where each hyperparameter of the December run comes from. |

`scripts/backup.sh` copies Olivia's `logs/` here and never deletes a log. (Until birget was retired it also kept
`current/` and `versions/` there.) The tracker runs it when it starts and whenever a run has ended;
`results/.backup_status.json` holds the result of the last one. After a run has ended, `scripts/pack_logs.py pack` and a
commit of `run_logs/` put its logs into git.

Rules for whoever works here (the user asked for these on 24 Nov 2026):

- Never delete or overwrite anything in `results/`, `logs/`, the machines' `logs/` or the birget backup, and never
  remove a run from `results/live_runs.json`, unless the user asks for that exact thing. A row is hidden on the page
  with its Hide/Delete buttons (undoable), not by deleting data.
- The row list of the page (names, hidden and deleted rows, colours) is `page/rows.json`, the same for every device.
  `scripts/page_state.py` (arun run `moe-page-state`, 127.0.0.1:8381, on the tailnet as port 8446 through
  `tailscale serve`) serves it to the page and applies the page's changes; `page/rows.log.jsonl` records every change.
  "Delete" on the page only marks a row in that file. Do not stop that run or remove those files unless asked.
- Never `aviz rm` the page `sweeps_ablations_plots` and never stop the tracker `moe-track` unless asked. Before
  removing any aviz, check that it is obsolete and not the live one; do not publish near-duplicates of the live page.
- The tracker never replaces a local log by a shorter copy, and the page is only republished when it builds.

## Notes

- The CUDA kernels are instantiated for the spec's shapes (d = 768, up to 256 experts, expert width 384, vocabulary
  32,768 or 16,384) and for the small test shapes. For any other shape run with `--set kern=triton`: the Triton
  versions are shape-generic and slower.
- `QUACK_CACHE_ENABLED=0` is set in `run.sh`: loading quack's on-disk kernel cache segfaults intermittently on
  Olivia's nodes (about half of fresh processes); compiling at start costs ~20 s.
- Speed on Olivia (27 Nov, 64 rows of 1,664 tokens per step): 413 ms per step, 258k tokens/s; forward and backward
  342 ms, optimizer 72 ms. MFU counting the 113.8M active parameters: 17.8%. See "KDA layers" for the comparison with
  attention in every layer (26 Nov, before the query-side gate: 372 ms, 287k tokens/s, 18.1% of 103.9M, 55 GB). The
  GPUs on Olivia are power-capped: the cap was active nearly all the time in every job, and the clock averaged 1,410
  to 1,600 of 1,980 MHz. On birget's A100: about 1.1 s per step, of which the per-expert products are more than half;
  the GPU is busy only a quarter of the time there, so that path has room.
- Two runs with the same seed differ. Two things do not repeat exactly: the attention backward (FlashAttention-4 on
  Olivia and Modal, torch's on birget: two calls with the same inputs give gradients that differ by a few parts in a
  thousand, found 26 Nov), and the optimizer's Triton kernel for the experts' up matrices (`kernels._muon_prep` with
  two matrices per expert): run twice on one GPU with the same inputs, in a few experts per layer 64 or 128
  neighbouring momentum entries of one row come out as if that step's gradient were zero there (found 25 Nov; the
  same call for the down matrices is exact). The effect on a run is tiny, but it is why the GPUs of a `gpus=N` run
  drift apart between the checks of `parallel.check`. Not fixed.
- Tried on 26 Nov 2026 at lr 3e-3 and 2,000 steps, and removed again (the runs are on the page): a table of bigram
  counts added to the logits (ahead of the plain run for 300 steps, then 1 to 3% behind), and DeepSeek's Engram, a
  hashed memory of 2- and 3-gram embeddings (held-out 1.0751 against 1.0646 without it; with its tables at 1 times lr,
  which keeps layer 0's expert routing from breaking down, still 0.4% behind at step 1,700). Both help for the first
  200 to 300 steps and then delay the drop the plain run makes around step 350.
- The always-on expert has every token of a step, 16 times the rows of a routed expert. The grouped GEMM that sums an
  expert's weight gradient over its rows handles such a group badly, so `FastModel._acc_dw` gives it the always-on
  expert's rows as 16 groups and adds them up (`split_on`). `check.py real` compares the two ways.

## The cooldown (8 Dec 2026)
Run `m1208_161822` continues `m1207_145816` from `step_23520.pt` (full lr, no anneal) on `data/cool_v1_t32768`
(`scripts/cool_build.py`, birget and Olivia): the agentic traces of kimi_traces (`traces_filter/agentic_cleaned_traces_sft`,
117,320 traces of five public agentic sets and the user's web-agent episodes, cleaned; 1.836B tokens in our tokenizer,
1.25x the K2 count) once, 45%, and replay of mix_v3_t8192 55% (articles 1.065B, Kimi 0.852B, raw 0.325B = all of it):
4.075B tokens, one pass = 7,788 steps of 16 rows of 32,768 (524k tokens, as before), steps 23,520 -> 31,308.
- Tool format (mwdf's chat template, the `<tool>` / `</tool>` tokens it reserved): `<bos><tool>[definitions as JSON]</tool>`
  first (if the trace has any), each call `<tool>{"name": .., "arguments": ..}</tool>` at the end of its assistant turn,
  each result `<tool>output</tool>` between turns. Traces longer than 32,768 tokens are cut into sequences (7% of them,
  75% of the web-agent episodes). Held out: 133 traces (2.2M tokens), `val_agentic`.
- lr: 1.32e-3 (the run's peak, kept with `lr_steps=29400 lr_rows=64`) falling linearly from step 23,520 to 20% of it
  at 31,308 (`decay_start`, `lr_floor`); the SFT continues from there to 1%, RL flat at 1% (the plan of 8 Dec).
- Documents are masked from each other (`doc_mask=1`: attention within a document, KDA state and filter history reset;
  documents start at 16-token chunks). RoPE base 1e6 (was 10k). MTP head on.
- train.py `--data_start 23520 --eval_at_start`: rows of the new corpus counted from that step, the checkpoint of that
  step may come from the old corpus, held-out loss before the first step.
- 3.6 s per step on 4 GH200 (2.1 s at 8k: the KDA recurrences run 2 rows of 32k per micro-batch, fewer chains in
  parallel); memory 97.3 GB as at 8k. About 8 hours.
- Held-out before the first step (masked, 32k, RoPE 1e6 not yet trained): articles 0.6109, kimi 0.5682, lesswrong
  0.9632, scott 1.0487, traces 0.7206, agentic 0.7828 (the last eval of the main run, unmasked at 8k: 0.6101, 0.5780,
  0.9464, 1.0405, 0.7099). The headline now includes agentic: compare the sets, not the headline.

## SFT after the cooldown (9 Dec 2026; prepared and tested, NOT started)
The user: "when done prepare sft and test it but do not start sft run". The plan of 8 Dec (STATE.md).
- Corpus `data/sft_v1_t32768` (birget and Olivia, sha256 checked; `scripts/sft_build.py`, from cool_build's tokenized traces):
  0.996B tokens, 164,596 documents, one pass = 30,416 rows of 32,768 = 1,901 steps (0.08% padding).
  - Agentic 0.796B: successful trajectories only, drawn at random from 95,364 of the 117,320 traces (1.324B tokens):
    open_swe resolved (8,027 of 13,648), termgrade reward 1 (12,965 of 21,676), openthoughts without an error result
    (10,255 of 17,241), web-agent episodes ended by a final answer (3,068 of 3,679), openresearcher and nemotron all.
    Loss only on the assistant turns (reasoning, text, tool calls, `<end_of_turn>`): 277M trained tokens (35%).
  - Replay 0.2B, every token trained: Kimi 0.100B and articles 0.075B the cooldown did not use, raw 0.025B.
  - Trained tokens 477M: agentic 58%, Kimi 21%, articles 16%, raw 5%.
  - `train_trained.bin`: one byte per token, 1 = a trained target. Held out: cool_v1's sets (all tokens, comparable with the
    cooldown) + `agentic_asst` (the 133 held-out traces, assistant tokens only: 0.87M of 2.24M); the headline weighs
    articles, kimi, raw and agentic_asst by their trained-token share.
- train.py (only when the corpus has train_trained.bin; otherwise unchanged): the mask of scored targets also needs the
  trained flag, the step's loss is the mean over its trained targets, held-out sets with `val_<name>_trained.bin` the same.
- Run (`python3 scripts/sft_launch.py --go`, only when the user says so): from the cooldown's step_31308.pt with its
  optimizer state, steps 31,308 -> 33,208, lr continues the cooldown's line: 2.64e-4 -> 1.3e-5 linear, no warm-up
  (`decay_start=23308 lr_floor=0.01 total_steps=33208`), all else as the cooldown, 4 GH200, about 2.6 h.

### The SFT run m1209_073133 (9 Dec 2026)
Started 08:31 CET (the user: "start the sft"), restarted 09:05 CET on the code below (the first job, 3303776, ran 75 steps
with the pretraining sampler; its log is logs/m1209_073133.try1_old_sampler.jsonl). Olivia jobs 3303777 -> 3303916.
- On the SFT page (sweeps_ablations_plots/sft/): results/sft_runs.json has the run with `"format": "train"`, `"from": 31308`;
  scripts/make_sft_page.py reads a train.py log (steps counted from 31,308; SFT held-out = agentic_asst in nats per
  trained token from the eval record's new `sets_loss`; pretraining held-out = the headline bits per byte; sets as sub-lines).
  scripts/track.py follows an Olivia SFT run by any job of its chain.
- Samples as the SFT runs v1-v5: on an SFT corpus train.py samples the prompts of src/sft_prompts.py (sampled only,
  random numbers 1000 + i, a completion ends at <end_of_turn> or end-of-text, also at step 0 after the start eval).
- Loss mask checked on 300 agentic documents with tools: trained 100% of assistant text, reasoning, tool calls and the
  turn's <end_of_turn>; 0% of tool definitions, user turns, tool results, the <assistant> token and the " think " cue before it.
  Replay documents: every token.
- SFT page layout (9 Dec 2026, the user): run list as a small tick list on the left (shows/hides, shared via page_state;
  short names from sft_runs.json "short"), training loss moving average 1/2/4/8/16 x 10 steps (as the main page;
  groups of 10 steps weighted by trained tokens, a running run's partial last group left out), samples at a step
  other than 0 side by side with step 0; the run table is folded under "Details". 8 colours (the main page's).
  Template before: scratchpad only.
