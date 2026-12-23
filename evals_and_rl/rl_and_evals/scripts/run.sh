#!/bin/bash
# run.sh <command ...>: a command of this project in the software of the machine it is on.
#   birget   the pretrain venv "sglang", GPU ${GPU:-3}
#   Olivia   the pretrain agent's sglang container (apptainer, arm64); the GPU Slurm gave the job
# code/src = a copy of pretrain_and_sft/src (rsynced from the VPS).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
if [ -d /cluster/projects/nn12233k ]; then
    cache=/cluster/work/projects/nn12233k/$USER/rl_and_evals/cache
    mkdir -p "$cache"
    image=/cluster/projects/nn12233k/$USER/pretrain/tools/containers/sglang-v0.5.10.post1-arm64.sif
    # the node's bubblewrap inside the container (the image has none): the sandboxes of rl/shell.py. --underlay: with the
    # default overlay the container's root mount is "unbindable" and bwrap cannot bind /usr (EINVAL).
    bw=(); [ -x /usr/bin/bwrap ] && bw=(--underlay --bind /usr/bin/bwrap:/usr/local/bin/bwrap)
    exec apptainer exec --nv --cleanenv --bind /cluster "${bw[@]}" "$image" env OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="$PWD" XDG_CACHE_HOME="$cache" QUACK_CACHE_DIR="$cache/quack" QUACK_CACHE_ENABLED=0 \
        RL_CKPT=/cluster/work/projects/nn12233k/$USER/pretrain-claude/ckpt/m1209_073133/step_33208.pt \
        RL_TOKENIZER=/cluster/projects/nn12233k/$USER/pretrain/data/sft_v1_t32768/tokenizer.json \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" "$@"
fi
cache=/data/students/wiwal2741/experiments/ratmodel/rl_and_evals/cache
mkdir -p "$cache"
exec env OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" XDG_CACHE_HOME="$cache" \
    RL_CKPT=/data/students/wiwal2741/experiments/ratmodel/rl_and_evals/ckpt/step_33208.pt \
    RL_TOKENIZER=/data/students/wiwal2741/experiments/ratmodel/train/data/sft_v1_t32768/tokenizer.json \
    CUDA_VISIBLE_DEVICES="${GPU:-3}" PATH="/data/students/wiwal2741/system/venvs/sglang/bin:/usr/local/cuda-13.0/bin:$PATH" \
    LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$@"
