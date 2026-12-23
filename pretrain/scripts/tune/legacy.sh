#!/bin/bash
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True
CHECK_TAIL=280 bash -eo pipefail scripts/check_all.sh
bash -eo pipefail scripts/bench20/check20.sh
python3 -u scripts/bench20/check_segments.py
