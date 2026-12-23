#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=small
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/run23/logs/%x-%j.out
# build.py ref, then build.py tok all (sbatch --job-name=r23-tok -c 128 --mem=400G -t 4:00:00 scripts/run23/build_tok.sh)
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
PY=/cluster/projects/nn12233k/wiwal2741/pretrain/tools/venv_x86/bin/python
$PY -u scripts/run23/build.py ref && $PY -u scripts/run23/build.py tok all --workers 124
