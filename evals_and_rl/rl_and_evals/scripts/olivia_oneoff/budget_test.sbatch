#!/bin/bash
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:40:00
#SBATCH --job-name=budget_test
# Submit with scripts/submit.sh: it gives sbatch the account and the log file and passes PROJECT and WORK to the job.
: "${PROJECT:?PROJECT is not set: submit with scripts/submit.sh (see README.md)}" "${WORK:?WORK is not set: submit with scripts/submit.sh (see README.md)}"
# Budgets test (12 Dec): 24 problems (8 per environment) x 16 rollouts, no training: base model and the r1 adapter (step 55),
# each with the prompts as they are and with "Answer with \boxed{} only". Runs from code_test (code/ belongs to r1_2xlr).
C=$PROJECT/rl_and_evals/code_test; OW=$WORK/rl_and_evals/out
cd $C
for m in base r1; do for v in cur box; do
  o=$OW/bt_${m}_${v}; extra=""; [ $m = r1 ] && extra="--resume"
  pr=$C/prompts; [ $v = box ] && pr=$C/prompts_boxed
  echo "######## $m $v"
  scripts/run.sh env RL_PROMPTS=$pr python3 scripts/rl_train.py --out $o --prompts 24 --n 16 --no_train --one_step --keep_rollouts 1 $extra || echo "FAILED $m $v"
done; done
