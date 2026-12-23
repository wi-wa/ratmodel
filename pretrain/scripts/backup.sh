#!/bin/bash
# backup.sh: copy the run logs and the page to birget. Nothing is destroyed by it, here or there.
#   1. the logs/ folders on Olivia and birget  ->  logs/   the raw step logs and outputs of every run there
#   2. this folder             ->  birget:$B/current/   (results/, logs/, report_live/, the code)
#      current/ becomes this folder as it is now. A file that changed, or that is gone here, since the last backup is
#      moved to birget:$B/versions/<time>/, so every old version stays.
# The tracker (scripts/track.py) runs it when a run finishes; it can also be run by hand at any time.
set -uo pipefail
L=/root/agents/projects/ratmodel/pretrain_and_sft
B=/data/students/wiwal2741/experiments/pretrain_claude_backup
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
stamp=$(date +%Y%m%d_%H%M%S)
ok=true
note=""
python3 "$L/scripts/places.py" logs || { ok=false; note="could not copy the logs from Olivia or birget; "; }
if $SSH birget "mkdir -p $B/current $B/versions"; then
    rsync -a -e "$SSH" --exclude __pycache__ --exclude '*.tmp' --exclude '.tracker.pid' --exclude '.backup_status.json' \
        --delete --backup --backup-dir="$B/versions/$stamp" "$L/" "birget:$B/current/" || { ok=false; note="${note}the copy to birget failed; "; }
else
    ok=false; note="${note}could not reach birget; "
fi
printf '{"ok": %s, "time": "%s", "note": "%s"}\n' "$ok" "$(date '+%Y-%m-%d %H:%M:%S')" "$note" > "$L/results/.backup_status.json"
echo "backup $stamp: $($ok && echo ok || echo "FAILED: $note")"
$ok
