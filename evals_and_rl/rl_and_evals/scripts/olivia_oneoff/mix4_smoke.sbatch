#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:20:00
#SBATCH --job-name=mix4_smoke
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/logs/%x-%j.out
# Two small training steps with all four environments (13 Dec).
cd /cluster/projects/nn12233k/wiwal2741/rl_and_evals/code
rm -rf /cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/out/mix4_smoke
scripts/run.sh python3 scripts/rl_train.py --out /cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/out/mix4_smoke --prompts 32 --n 8 --steps 2 --keep_rollouts 1 || echo "FAILED"
