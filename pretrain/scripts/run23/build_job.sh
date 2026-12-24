#!/bin/bash
# (Give --account=$ACCOUNT --output=$WORK/run23/logs/%x-%j.out on the sbatch line: scripts/local.env has the values.)
#SBATCH --partition=small
# One step of scripts/run23/build.py on an Olivia CPU node, in the x86 environment (not the GPU container):
#   sbatch --account=$ACCOUNT --output=$WORK/run23/logs/%x-%j.out --job-name=r23-tok -c 128 --mem=400G -t 4:00:00 scripts/run23/build_job.sh tok all
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
exec $RATMODEL_PROJECT/pretrain/tools/venv_x86/bin/python -u scripts/run23/build.py "$@"
