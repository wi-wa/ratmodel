#!/bin/bash
# Run on one Hopper with the full hidden width and nonzero output weights.
set -eu
export PYTORCH_ALLOC_CONF=expandable_segments:True
dir=results/tune/${1:-controlled}
mkdir -p "$dir"
python3 -u scripts/tune/packed.py
python3 -u scripts/tune/operators.py
python3 -u scripts/tune/momentum.py
# Run each shape independently. Preserve a failing exit status.
rc=0
check() {
    tag=$1
    shift
    echo "Checking $tag"
    python3 -u scripts/tune/compare.py "$@" --strict --out "$dir/$tag" || rc=1
}
check replay --rows 4 --micros 3 --replay
check math --rows 1
check two --rows 2 --replay
check three --rows 3 --replay
exit "$rc"
