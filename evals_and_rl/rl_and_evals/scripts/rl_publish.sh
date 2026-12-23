#!/bin/bash
# rl_publish.sh <run> [birget|olivia|modal]: fetch the run's log and saved rollouts from the machine it runs on, build the page,
# publish it with aviz.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
run=${1:-rl_math_v1}
case ${2:-birget} in
    olivia) src=olivia:/cluster/work/projects/nn12233k/wiwal2741/rl_and_evals/out ;;
    *) src=birget:/data/students/wiwal2741/experiments/ratmodel/rl_and_evals/out ;;
esac
mkdir -p results/$run
if [ "${2:-birget}" = modal ]; then                              # the Modal volume ratmodel-rl (scripts/modal_rl.py)
    modal volume get --force ratmodel-rl /out/$run/log.jsonl results/$run/log.jsonl > /dev/null 2>&1 || true
    [ -s results/$run/config.json ] || modal volume get --force ratmodel-rl /out/$run/config.json results/$run/config.json > /dev/null 2>&1 || true
    for f in $(modal volume ls ratmodel-rl /out/$run 2>/dev/null | grep -o 'rollouts_step[0-9]*\.jsonl'); do
        [ -s results/$run/$f ] || modal volume get --force ratmodel-rl /out/$run/$f results/$run/$f > /dev/null 2>&1 || true
    done
else
rsync -a --include 'log.jsonl' --include 'config.json' --include 'rollouts_step*.jsonl' --exclude '*' $src/$run/ results/$run/ 2>/dev/null || true   # (before the first step there is nothing to fetch: the page says so)
fi
touch results/$run/log.jsonl
case $run in rl_calc_*|rl_math_*) title="RL on MATH: $run" ;; *) title="RL: $run" ;; esac
python3 scripts/rl_page.py results/$run/log.jsonl results/$run/page.html "$title"
aviz publish $run results/$run/page.html --title "$title"
