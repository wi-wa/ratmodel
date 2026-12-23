#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:10:00
#SBATCH --job-name=moe
#SBATCH --output=logs/slurm-%j.out
# One Olivia job: the command given to sbatch after this file's name, through scripts/run.sh (the container).
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
exec scripts/run.sh "$@"
