#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=small
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/mix_v2/logs/%x-%j.out
# One step of scripts/mix2_build.py on an Olivia CPU node, in the x86 environment (not the GPU container):
#   sbatch --job-name=mix2-web -c 64 --mem=200G -t 12:00:00 scripts/mix2_job.sh web --workers 60
cd /cluster/projects/nn12233k/wiwal2741/pretrain/claude
exec /cluster/projects/nn12233k/wiwal2741/pretrain/tools/venv_x86/bin/python -u scripts/mix2_build.py "$@"
