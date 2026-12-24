#!/bin/bash
# long.sh <ckpt_dir> <previous job id>: one long job of a run made of phases (24 Dec 2026: the user, "do the one long job
# thing": the 4-hour singleton chain waited ~8 h in the queue per job, as a dependent job builds no priority). Submitted
# eligible at once (no dependency); it never trains while the previous job of the run is in the queue:
#   - previous job not in the queue: go on at once.
#   - running: every 30 s compare the work a cancel loses (time since the newest step_*.pt) with the time waiting costs
#     (until its next hourly checkpoint, or until its own end at --job_minutes 225): cancel it when that loses less, else wait.
#     Then wait until it has left the queue altogether (squeue shows a completing job too). Checkpoints are written
#     atomically (.tmp + rename), so a cancel never leaves a broken newest checkpoint.
# Then scripts/run.sh python3 scripts/run23/phase.py <ckpt_dir> (the phases' --job_minutes in <ckpt_dir>/phases.json match
# this job's time limit). Runs outside the container (it needs squeue / scancel).
#   cd <frozen code> && sbatch --account=$ACCOUNT --partition=accel --job-name=<run> --nodes=1 --gpus=4 --gpus-per-node=4 \
#     --cpus-per-task=64 --mem=640G --time=66:00:00 --output=<logs>/slurm-%j.out scripts/run23/long.sh <ckpt_dir> <prev>
cd "${SLURM_SUBMIT_DIR:?submit from the frozen code folder}"
export JOB_T0=$(date +%s)
CK=$1; PREV=$2; EVERY=${EVERY:-3600}; PREV_MIN=${PREV_MIN:-226}
echo "long.sh: $(date) job $SLURM_JOB_ID, run folder $CK, previous job $PREV"
q() { local o; o=$(squeue -h -j "$PREV" -o "%T|%S" 2>&1); local r=$?; if [ $r -ne 0 ] && ! grep -q "Invalid job id" <<<"$o"; then echo "ERR"; else grep -v "Invalid job id" <<<"$o"; fi; }
cancelled=0
while true; do
  s=$(q)
  if [ "$s" = ERR ]; then echo "long.sh: squeue failed, retry"; sleep 30
  elif [ -z "$s" ]; then echo "long.sh: $(date +%T) previous job $PREV not in the queue"; break
  elif [ "${s%%|*}" = RUNNING ] && [ $cancelled = 0 ]; then
    now=$(date +%s); start=$(date -d "${s#*|}" +%s)
    newest=$(ls -t "$CK"/step_*.pt 2>/dev/null | head -1)
    since=$(( now - $( [ -n "$newest" ] && stat -c %Y "$newest" || echo "$start") ))
    rem=$(( start + PREV_MIN * 60 - now )); nxt=$(( EVERY - since )); [ $nxt -lt 0 ] && nxt=0
    wait=$(( rem < nxt ? rem : nxt ))
    if [ $since -le $wait ]; then
      echo "long.sh: $(date +%T) cancelling $PREV (newest checkpoint $(basename "$newest") ${since}s old; waiting would cost ${wait}s)"
      scancel "$PREV"; cancelled=1
    else
      echo "long.sh: $(date +%T) $PREV running: a cancel would lose ${since}s, waiting costs ${wait}s: wait"
      sleep 30
    fi
  else
    sleep 15                                         # pending, completing or cancelled: wait until it has left the queue
  fi
  if [ $(( $(date +%s) - JOB_T0 )) -gt 18000 ]; then echo "long.sh: previous job still there after 5 h: exit"; exit 1; fi
done
echo "long.sh: newest checkpoint $(ls -t "$CK"/step_*.pt 2>/dev/null | head -1)"
exec scripts/run.sh python3 scripts/run23/phase.py "$CK"
