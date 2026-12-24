#!/bin/bash
# (Give --account=$ACCOUNT --output=$WORK/run23/logs/%x-%j.out on the sbatch line: scripts/local.env has the values.)
#SBATCH --partition=small
# build.py merge, then the steps of every corpus (sbatch --account=$ACCOUNT --output=$WORK/run23/logs/%x-%j.out --job-name=r23-merge -c 32 --mem=400G -t 3:00:00 scripts/run23/build_all.sh)
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
PY=$RATMODEL_PROJECT/pretrain/tools/venv_x86/bin/python
D=$RATMODEL_PROJECT/pretrain/data
$PY -u scripts/run23/build.py merge "$@" || exit 1
$PY -u scripts/run23/steps.py $D/r23_main_t8192 8192 0 128 &
$PY -u scripts/run23/steps.py $D/r23_cool_t32768 32768 1 32 &
$PY -u scripts/run23/steps.py $D/r23_sft_t32768 32768 1 32 &
wait
