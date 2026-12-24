#!/bin/bash
# run.sh <command ...>: a command of this project in the software of the machine it is on.
#   birget   the pretrain venv "sglang", GPU ${GPU:-3}
#   Olivia   the pretrain agent's sglang container (apptainer, arm64); the GPU Slurm gave the job
# code/src = a copy of pretrain_and_sft/src (rsynced from the VPS).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
. scripts/env.sh                                                 # PROJECT, WORK, BIRGET_ROOT, BIRGET_VENV (.env.local)
# The tokenizer is the repository's pretrain/tokenizer/tokenizer.json: found there when this folder is inside a clone
# (evals_and_rl/rl_and_evals), or as tokenizer.json in this folder when only this folder was copied to the machine.
if [ -z "${RL_TOKENIZER:-}" ]; then
    for t in "$PWD/../../pretrain/tokenizer/tokenizer.json" "$PWD/tokenizer.json"; do
        [ -f "$t" ] && { RL_TOKENIZER=$(readlink -f "$t"); break; }
    done
fi
[ -n "${RL_TOKENIZER:-}" ] || { echo "RL_TOKENIZER is not set and no tokenizer was found: copy the repository's pretrain/tokenizer/tokenizer.json to $PWD/tokenizer.json (see README.md)" >&2; exit 1; }
if [ -d /cluster/projects ]; then
    need PROJECT WORK
    cache=$WORK/rl_and_evals/cache
    mkdir -p "$cache"
    image=$PROJECT/pretrain/tools/containers/sglang-v0.5.10.post1-arm64.sif
    # the node's bubblewrap inside the container (the image has none): the sandboxes of rl/shell.py. --underlay: with the
    # default overlay the container's root mount is "unbindable" and bwrap cannot bind /usr (EINVAL).
    bw=(); [ -x /usr/bin/bwrap ] && bw=(--underlay --bind /usr/bin/bwrap:/usr/local/bin/bwrap)
    exec apptainer exec --nv --cleanenv --bind /cluster "${bw[@]}" "$image" env OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="$PWD" XDG_CACHE_HOME="$cache" QUACK_CACHE_DIR="$cache/quack" QUACK_CACHE_ENABLED=0 \
        RL_CKPT=$WORK/pretrain-claude/ckpt/m1209_073133/step_33208.pt \
        RL_TOKENIZER="$RL_TOKENIZER" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" "$@"
fi
need BIRGET_ROOT BIRGET_VENV
cache=$BIRGET_ROOT/rl_and_evals/cache
mkdir -p "$cache"
exec env OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" XDG_CACHE_HOME="$cache" \
    RL_CKPT=$BIRGET_ROOT/rl_and_evals/ckpt/step_33208.pt \
    RL_TOKENIZER="$RL_TOKENIZER" \
    CUDA_VISIBLE_DEVICES="${GPU:-3}" PATH="$BIRGET_VENV/bin:/usr/local/cuda-13.0/bin:$PATH" \
    LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$@"
