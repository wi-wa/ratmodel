#!/bin/bash
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:20:00
#SBATCH --job-name=mix4_smoke
# Submit with scripts/submit.sh: it gives sbatch the account and the log file and passes PROJECT and WORK to the job.
: "${PROJECT:?PROJECT is not set: submit with scripts/submit.sh (see README.md)}" "${WORK:?WORK is not set: submit with scripts/submit.sh (see README.md)}"
# Two small training steps with all four environments (13 Dec).
cd $PROJECT/rl_and_evals/code
rm -rf $WORK/rl_and_evals/out/mix4_smoke
scripts/run.sh python3 scripts/rl_train.py --out $WORK/rl_and_evals/out/mix4_smoke --prompts 32 --n 8 --steps 2 --keep_rollouts 1 || echo "FAILED"
