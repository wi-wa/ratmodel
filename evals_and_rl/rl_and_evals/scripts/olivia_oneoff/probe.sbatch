#!/bin/bash
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:05:00
#SBATCH --job-name=probe
# Submit with scripts/submit.sh: it gives sbatch the account and the log file and passes PROJECT and WORK to the job.
: "${PROJECT:?PROJECT is not set: submit with scripts/submit.sh (see README.md)}" "${WORK:?WORK is not set: submit with scripts/submit.sh (see README.md)}"
cd $PROJECT/rl_and_evals/code
echo "##### HOST"; bash scripts/probe.sh
echo "##### CONTAINER"; scripts/run.sh bash scripts/probe.sh
