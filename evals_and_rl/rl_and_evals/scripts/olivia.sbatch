#!/bin/bash
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:20:00
#SBATCH --job-name=rl
# Submit with scripts/submit.sh: it gives sbatch the account and the log file and passes PROJECT and WORK to the job.
: "${PROJECT:?PROJECT is not set: submit with scripts/submit.sh (see README.md)}" "${WORK:?WORK is not set: submit with scripts/submit.sh (see README.md)}"
# One Olivia job (one GH200): scripts/submit.sh [-t ..] [-J name] scripts/olivia.sbatch <command ...>, from the code folder.
cd $PROJECT/rl_and_evals/code
exec scripts/run.sh "$@"
