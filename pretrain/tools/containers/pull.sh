#!/bin/bash
# The container every Olivia run uses ($PROJECT/pretrain/tools/containers/sglang-v0.5.10.post1-arm64.sif, scripts/run.sh):
# pulled by this script as Olivia job 3284317 on 7 Dec 2026. The private values of that copy are replaced by the
# placeholders of README "Local values" (scripts/local.env); the image and the pull command are as they were.
#   sbatch --account=$ACCOUNT --output=$PROJECT/pretrain/tools/containers/pull-%j.out tools/containers/pull.sh   (from the code folder)
#SBATCH --partition=small
#SBATCH --job-name=sglang-pull
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
. "${SLURM_SUBMIT_DIR:?submit from the code folder}/scripts/local.sh"; need RATMODEL_PROJECT RATMODEL_WORK
export APPTAINER_CACHEDIR=$RATMODEL_WORK/apptainer_cache APPTAINER_TMPDIR=$RATMODEL_WORK/apptainer_cache
cd $RATMODEL_PROJECT/pretrain/tools/containers
apptainer pull --arch arm64 sglang-v0.5.10.post1-arm64.sif docker://lmsysorg/sglang:v0.5.10.post1 && ls -la sglang-v0.5.10.post1-arm64.sif && echo PULL_DONE
