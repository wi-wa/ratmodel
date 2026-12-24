#!/bin/bash
# rl_autopublish.sh <run> <steps> [birget|olivia|modal]: republish the run's page whenever its log has a new line (checked every minute);
# ends when the last step is in the log; before the first step the page says there are none.
cd "$(dirname "$(readlink -f "$0")")/.."
. scripts/env.sh
run=${1:-rl_math_v1}; steps=${2:-128}; last=-1
host=${3:-birget}
if [ $host = olivia ]; then need WORK; log=$WORK/rl_and_evals/out/$run/log.jsonl
elif [ $host != modal ]; then need BIRGET_ROOT; log=$BIRGET_ROOT/rl_and_evals/out/$run/log.jsonl; fi
while true; do
    if [ $host = modal ]; then
        modal volume get --force ratmodel-rl /out/$run/log.jsonl /tmp/rl_autopublish_$run.jsonl > /dev/null 2>&1; n=$(wc -l < /tmp/rl_autopublish_$run.jsonl 2>/dev/null || echo 0)
    else
    n=$(ssh $host "wc -l < $log" 2>/dev/null || echo 0)
    fi
    if [ "$n" != "$last" ]; then
        scripts/rl_publish.sh "$run" "$host" > /dev/null 2>&1 && { last=$n; echo "$(date +%H:%M) published at $n log lines"; }
        grep -qE "\"kind\": \"(eval|step)\", \"step\": $steps," results/$run/log.jsonl 2>/dev/null && { echo "run complete"; exit 0; }
    fi
    sleep 60
done
