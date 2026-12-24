#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:40:00
#SBATCH --job-name=chat_test
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/logs/%x-%j.out
# Chat environment test (13 Dec): 96 conversations x 8 rollouts at level 2, no training: SFT checkpoint and the r1 adapter (step 115).
C=/cluster/projects/nn12233k/wiwal2741/rl_and_evals/code_test; OW=/cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/out
cd $C
for m in base rl; do
  o=$OW/ct_$m; extra=""; [ $m = rl ] && extra="--resume"
  echo "######## $m"
  scripts/run.sh python3 scripts/rl_train.py --out $o --env chat --level 2 --prompts 96 --n 8 --no_train --one_step --keep_rollouts 1 $extra || echo "FAILED $m"
done
