#!/bin/bash
# submit.sh [sbatch options] <script.sbatch> [command ...]: sbatch on Olivia with the account and the log folder taken
# from PROJECT, WORK and ACCOUNT (.env.local or the environment; see README.md). The job inherits the three variables.
#   scripts/submit.sh -J r3_mix4 -t 04:00:00 scripts/olivia.sbatch python3 scripts/rl_train.py --out $WORK/rl_and_evals/out/r3_mix4 --resume
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/env.sh"
need PROJECT WORK ACCOUNT
export PROJECT WORK ACCOUNT
mkdir -p "$WORK/rl_and_evals/logs"
exec sbatch --account="$ACCOUNT" --output="$WORK/rl_and_evals/logs/%x-%j.out" --export=ALL "$@"
