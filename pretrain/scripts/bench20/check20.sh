#!/bin/bash
# correctness checks for the 20-layer widths (d 1,280, experts of 320, 10 heads / 2 key-value heads)
cd "$(dirname "$(readlink -f "$0")")/../.."
for c in "check_swiglu.py" "check_mix.py" "check_kda.py" "check.py real w20" "check.py real" "check.py small"; do
    echo "================ $c"
    python3 scripts/$c 2>&1 | tail -40
done
