#!/bin/bash
# run.sh <command ...>: a command of this project in the software of the machine it is on, with the settings every
# run gets. Whatever starts scripts/train.py goes through it: Olivia's Slurm jobs (scripts/run.sbatch), the runs on
# birget (launch.py on=birget) and the container on Modal (scripts/modal_app.py).
#   Olivia   the sglang container v0.5.10.post1 (apptainer); the GPUs Slurm gave the job
#   birget   the venv "sglang" (torch 2.9.1 like the container; later versions of FlashAttention-4 and quack, which
#            the A100 cannot use anyway: src/fast_model.py) and the nvcc of /usr/local/cuda-13.0; the first free GPUs
#            (GPUS=N of them, default 1; free: holding under 100 MiB) unless CUDA_VISIBLE_DEVICES is set
#   Modal    already inside the same container
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
mkdir -p logs
if [ -d /cluster/projects/nn12233k ]; then
    cache=/cluster/work/projects/nn12233k/$USER/pretrain-claude/cache
elif [ -d /data/students/wiwal2741 ]; then
    cache=/data/students/wiwal2741/experiments/ratmodel/train/cache
else
    cache=/tmp/cache
fi
mkdir -p "$cache"
vars=(JOB_T0="${JOB_T0:-$(date +%s)}" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
      XDG_CACHE_HOME="$cache" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
      QUACK_CACHE_DIR="$cache/quack" QUACK_CACHE_ENABLED=0)
if [ -d /cluster/projects/nn12233k ]; then
    # (our own copy since 7 Dec 2026: the one in antiobfbench/containers, another project, is gone; pulled from
    # docker://lmsysorg/sglang:v0.5.10.post1 with apptainer pull --arch arm64, tools/containers/pull.sh)
    image=/cluster/projects/nn12233k/$USER/pretrain/tools/containers/sglang-v0.5.10.post1-arm64.sif
    exec apptainer exec --nv --cleanenv --bind /cluster "$image" env "${vars[@]}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" "$@"
elif [ -d /data/students/wiwal2741 ]; then
    if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
        n=${GPUS:-1}
        CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 100 {print $1}' | head -n "$n" | paste -sd, -)
        if [ "$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | grep -c .)" != "$n" ]; then
            echo "run.sh: birget has fewer than $n free GPUs (nvidia-smi)"; exit 1
        fi
        echo "run.sh: GPU $CUDA_VISIBLE_DEVICES of birget"
    fi
    exec env "${vars[@]}" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" PATH="/data/students/wiwal2741/system/venvs/sglang/bin:/usr/local/cuda-13.0/bin:$PATH" \
        LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$@"
else
    exec env "${vars[@]}" "$@"
fi
