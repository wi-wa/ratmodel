#!/bin/bash
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:40:00
#SBATCH --job-name=chat_test
# Submit with scripts/submit.sh: it gives sbatch the account and the log file and passes PROJECT and WORK to the job.
: "${PROJECT:?PROJECT is not set: submit with scripts/submit.sh (see README.md)}" "${WORK:?WORK is not set: submit with scripts/submit.sh (see README.md)}"
# Chat environment test (13 Dec): 96 conversations x 8 rollouts at level 2, no training: SFT checkpoint and the r1 adapter (step 115).
C=$PROJECT/rl_and_evals/code_test; OW=$WORK/rl_and_evals/out
cd $C
for m in base rl; do
  o=$OW/ct_$m; extra=""; [ $m = rl ] && extra="--resume"
  echo "######## $m"
  scripts/run.sh python3 scripts/rl_train.py --out $o --env chat --level 2 --prompts 96 --n 8 --no_train --one_step --keep_rollouts 1 $extra || echo "FAILED $m"
done
