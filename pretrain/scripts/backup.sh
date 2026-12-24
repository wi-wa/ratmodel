#!/bin/bash
# backup.sh: copy the logs/ folder of Olivia into logs/ here. Nothing is destroyed by it, here or there.
# Until 24 Dec 2026 it also copied birget's logs/ and this whole folder to birget (experiments/pretrain_claude_backup,
# frozen since 9 Dec). birget is retired: its code root and logs/ are deleted and this VPS cannot reach it. The copy of
# the logs off this machine is now run_logs/ in git (scripts/pack_logs.py; commit it after a run has ended).
# The tracker (scripts/track.py) runs it when a run finishes; it can also be run by hand at any time.
set -uo pipefail
L=/root/agents/projects/ratmodel/pretrain
ok=true
note=""
python3 "$L/scripts/places.py" logs || { ok=false; note="could not copy the logs from Olivia; "; }
printf '{"ok": %s, "time": "%s", "note": "%s"}\n' "$ok" "$(date '+%Y-%m-%d %H:%M:%S')" "$note" > "$L/results/.backup_status.json"
echo "backup $(date +%Y%m%d_%H%M%S): $($ok && echo ok || echo "FAILED: $note")"
$ok
