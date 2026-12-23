#!/bin/bash
# check_all.sh: the correctness checks, one after the other (scripts/run.sh scripts/check_all.sh on any machine).
# Each line is a check of the fast path against the autograd reference; a failed one does not stop the rest.
cd "$(dirname "$(readlink -f "$0")")/.."
for c in "check.py small" "check.py small noloop" "check.py heads" "check.py small coarse" "check.py small norecomp" "check.py small nokda" "check.py small nogate noqgate" \
         "check.py small vnorm" "check.py heads vnorm" "check_sample.py" "check_sample.py nokda" "check_optim.py" "check_packing.py" "check_kda.py" \
         "check_mix.py" "check_docs.py" "check_recompute.py" "check_swiglu.py" "check_embedding.py"; do
    echo "================ $c"
    python3 scripts/$c 2>&1 | tail -${CHECK_TAIL:-14}
done
