#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:05:00
#SBATCH --job-name=probe
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/logs/%x-%j.out
cd /cluster/projects/nn12233k/wiwal2741/rl_and_evals/code
echo "##### HOST"; bash scripts/probe.sh
echo "##### CONTAINER"; scripts/run.sh bash scripts/probe.sh
