#!/bin/bash
# Invoke via scripts/run.sbatch from the code root. One allocation for every case.
set -euo pipefail
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
tag=$1
shift
mkdir -p results/tune/"$tag"
export PYTORCH_ALLOC_CONF=expandable_segments:True
base=(n_layer=20 kv_ratio=5 ctx=8192 lr=0.002639 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps=29400)
flags=(--config configs/main.json --data $RATMODEL_PROJECT/pretrain/data/mix_v3_t8192 --gpus 4 --eval_n 0 --ckpt_n 0 --sample_n 0)
for spec in "$@"; do
    IFS=: read -r name steps rows mb mode opts <<< "$spec"
    out="results/tune/$tag/$name"
    main=scripts/train.py
    # qualityProfile* also runs the held-out pass and logs head checks.
    [[ $name == profile* || $name == qualityProfile* ]] && main=scripts/tune/profile_step.py
    echo "$spec"
    extra=()
    if [[ -n "$opts" ]]; then IFS=, read -r -a extra <<< "$opts"; fi
    # First evaluation at the stop point. Preserve the complete LR horizon.
    qa=()
    if [[ $name == quality* ]]; then
        qa=(--eval_n "$(( (29400+steps/2) / steps ))" --track_every 10 --log "$out.jsonl")
        if [[ -e "$out.jsonl" ]]; then echo "Already exists: $out.jsonl"; exit 1; fi
    fi
    python3 "$main" "${base[@]}" batch_seqs="$rows" micro_seqs="$mb" kda_segments=-1 "${extra[@]}" "${flags[@]}" \
        "${qa[@]}" --shard "$mode" --stop_after "$steps" --out "$out.json" 2>&1 | tee "$out.txt"
    test -s "$out.json"
done
