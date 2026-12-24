#!/bin/bash
# (Give --account=$ACCOUNT --output=$WORK/mix_v2/logs/%x-%j.out on the sbatch line: scripts/local.env has the values.)
#SBATCH --partition=small
# One step of scripts/mix2_build.py on an Olivia CPU node, in the x86 environment (not the GPU container):
#   sbatch --account=$ACCOUNT --output=$WORK/mix_v2/logs/%x-%j.out --job-name=mix2-web -c 64 --mem=200G -t 12:00:00 scripts/mix2_job.sh web --workers 60
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
exec $RATMODEL_PROJECT/pretrain/tools/venv_x86/bin/python -u scripts/mix2_build.py "$@"
