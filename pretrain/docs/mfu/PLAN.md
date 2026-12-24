# Plan: raise MFU of the 20-layer model on Olivia

Written by master Claude for the user, 22 Dec 2026. The user's instruction: do all three steps below, in order.
Budget: **6 GPU-hours on Olivia in total** for all testing and benchmarking (counted per GPU: a 4-GPU job that
runs 30 minutes costs 2). No training run, no corpus building.

## Where things stand
The model: MoE language model, width 1,280, 20 layers, layers 5-14 run 3 times (40 layer passes), 256 experts of
width 320 per layer, KDA layers, MTP head, rows of 8,192 tokens, 4 H200/GH200 GPUs on Olivia.
The `pretrain_and_sft` agent (Claude) made it run today and measured, in one job:

| Setup (4 GPUs, 8k rows, MTP) | ms/step | tokens/s | MFU |
|---|---|---|---|
| 16 layers, 64 rows | 2,093 | | 13.1% |
| 16 layers, 128 rows | | | 13.6% |
| 20 layers, 64 rows, micro-batch 4 | 4,054 | 129.3k | 13.1% |
| 20 layers, 128 rows, micro-batch 4 | 7,947 | 132.0k | 13.3% |
| 20 layers, micro-batch 8 | out of memory | | |
| 32k context | | | 16L 7.2%, 20L 6.3% |

What limits it, as measured: the KDA recurrence is 30% of the 20-layer step and costs about 5 ms per pass whether
the micro-batch has 4 rows or 8 (latency-bound), and activation memory (10.6 GB per 8k row over 40 passes) caps the
micro-batch at 4 rows. Fixed memory per GPU is 51 GB of 96 with expert sharding (`train.py --shard 2`). Smaller
costs: depth-mix backward 8.6%, MTP head 4.3%.

Read first (all read-only to you):
- `/root/agents/projects/ratmodel/pretrain_and_sft/README.md`: sections "20 layers", "KDA layers", "The three
  machines", "The main model since 29 Nov", and the sharded-optimizer and KDA-recomputation notes.
- `/root/agents/projects/ratmodel/pretrain_and_sft/STATE.md` (top section) and `CLAUDE.md` (its notes to self hold
  hard-won lessons: speed is only comparable inside one job, register and shared-memory limits of the KDA backward
  kernel, a NaN layer goes dead silently, never explain worse agreement at a new width away as noise).
- Code: `src/` (`fast_model.py`, `parallel.py`, `optim.py`, `cuda/kda.cu`, `cuda/moek.cu`), `scripts/bench20/`
  (the benchmark, check and shard-test scripts it used), `results/bench20/` (its raw outputs and `summary.json`).
- `/root/agents/CLAUDE.md` and `../user_notes/`.

## Rules
- **Work in your own copy.** Copy `src/`, `scripts/`, `configs/` from `pretrain_and_sft/` into this folder and
  change them here. Never edit anything under `pretrain_and_sft/`: its launcher copies that folder into real runs,
  so an untested change there goes straight into training. Never touch its `results/`, `logs/` or checkpoints.
- On Olivia use your own code folder `/cluster/projects/nn12233k/wiwal2741/pretrain/cdx_dev` (copy from
  `pretrain/claude_dev20`, which has the 20-layer code; leave the other folders alone). Reuse the existing
  container and venv as `scripts/run.sh` does.
- Olivia: `ssh olivia '<command>'` goes through a shared login. Check `ssh -O check olivia` first; if it fails,
  stop and tell the user, never retry logins. Birget is NOT reachable from this machine: don't ssh there.
- Jobs: short Slurm jobs only (`sbatch`, as `scripts/bench20/*.sh` do). Check a job's real state with
  `squeue`/`sacct`, with a hard timeout on every wait. No watchers or pollers that report on their own.
- Compare within one job: measure the baseline (20 layers, micro-batch 4, `--shard 2`) and the change in the same
  job, because node clocks differ 5-10% between jobs. Use the same MFU definition as the existing numbers
  (`cfg.flop_params()`, MTP head not counted).
- Every change must stay exact: the existing checks (`scripts/check_all.sh`, `scripts/bench20/check20.sh`,
  `check_kda.py`, `check_mix.py`, `check_recompute.py`) must pass, and a short run with the change must match the
  run without it to the tolerance those tests already use (1e-4 for sharded vs not). Keep the 16-layer
  configuration working and unchanged in speed.
- Keep a running count of GPU-hours used in `STATE.md` (`sacct -X -n -P -o elapsedraw,alloctres`, seconds times
  the job's `gres/gpu=N`). Stop at 6, even mid-plan, and report what is left.
- Keep `STATE.md` current (settings, job IDs, results, decisions). Do the whole plan without stopping to ask.

## Step 1: fit more rows per micro-batch by streaming gradients
Today each GPU keeps every layer's gradient buffer until the end of the step, because the looped layers add to
theirs over three passes. Change it so each layer's gradient contribution is sent to its owner GPU (or reduced)
after each pass and the buffer freed, so the memory goes to activations. Goal: micro-batch 6 rows of 8k (the
previous agent's guess: about +10% MFU). Measure memory per GPU and MFU at micro-batch 4, 5, 6.

## Step 2: cut activation memory further
Activations are about 1.3 MB per token at 20 layers, mostly each expert's pre-activation and the KDA projections.
Recompute what is cheap to recompute in the backward pass instead of storing it (the code already has KDA
recomputation, `cfg.recompute`, as a model). Alone this costs about 12% compute for 6 rows, so judge it combined
with step 1: the goal is micro-batch 8 rows. Keep it only if MFU is higher than step 1 alone; report both.

## Step 3: a KDA kernel that is not latency-bound
The recurrence runs each row's chain from start to end, so its time does not fall with fewer chains. Design and
build a kernel that splits each chain into segments processed in parallel (for example a chunked or
scan-style formulation with a short sequential stitch), forward and backward, exact against the current kernel
(`check_kda.py`). Measure at 8k and at 32k context, where KDA is 54-61% of the step and MFU only 6-7%.
Respect the known limits (backward kernel at most 255 registers / 37,888 bytes of shared memory, or its time
jumps 60%). If a full kernel does not fit the budget, deliver the design, what you measured and the expected gain.

## Report when done
- A table in the same form as above: baseline and each step, ms/step, tokens/s, MFU, memory per GPU, measured in
  one job; and the 32k numbers for step 3.
- What you changed (files), which checks pass, anything that failed or was dropped and why.
- GPU-hours used. Projected wall time and GPU-hours for 32B tokens with the best settings.
- How to adopt it: the exact files to copy into `pretrain_and_sft/` (do not copy them yourself).
