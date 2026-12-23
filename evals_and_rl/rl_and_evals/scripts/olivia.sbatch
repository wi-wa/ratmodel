#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:20:00
#SBATCH --job-name=rl
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/logs/%x-%j.out
# One Olivia job (one GH200): sbatch [-t ..] [-J name] scripts/olivia.sbatch <command ...>, from the code folder.
cd /cluster/projects/nn12233k/wiwal2741/rl_and_evals/code
exec scripts/run.sh "$@"
