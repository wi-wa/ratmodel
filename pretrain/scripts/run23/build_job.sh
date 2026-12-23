#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=small
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/run23/logs/%x-%j.out
# One step of scripts/run23/build.py on an Olivia CPU node, in the x86 environment (not the GPU container):
#   sbatch --job-name=r23-tok -c 128 --mem=400G -t 4:00:00 scripts/run23/build_job.sh tok all
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
exec /cluster/projects/nn12233k/wiwal2741/pretrain/tools/venv_x86/bin/python -u scripts/run23/build.py "$@"
