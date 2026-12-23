#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=small
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/run23/logs/%x-%j.out
# build.py merge, then the steps of every corpus (sbatch --job-name=r23-merge -c 32 --mem=400G -t 3:00:00 scripts/run23/build_all.sh)
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
PY=/cluster/projects/nn12233k/wiwal2741/pretrain/tools/venv_x86/bin/python
D=/cluster/projects/nn12233k/wiwal2741/pretrain/data
$PY -u scripts/run23/build.py merge "$@" || exit 1
$PY -u scripts/run23/steps.py $D/r23_main_t8192 8192 0 128 &
$PY -u scripts/run23/steps.py $D/r23_cool_t32768 32768 1 32 &
$PY -u scripts/run23/steps.py $D/r23_sft_t32768 32768 1 32 &
wait
