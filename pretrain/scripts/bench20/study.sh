#!/bin/bash
# Usage: study.sh <tag> <steps> name:shard:micro:global_rows[:override,...] ...
set -u
cd "$(dirname "$(readlink -f "$0")")/../.."
tag=$1; steps=$2; shift 2
# A single allocation for the full comparison, in order. Invoke with
# study.sh stream 8 base:2:4:64 s4:3:4:64 s5:3:5:64 s6:3:6:64
if [[ $tag == stream ]]; then
    set -- "$@" q14:3:8:64:recompute_qkv=1,recompute_moe=14 \
        q40:2:8:64:recompute_qkv=1,recompute_moe=40 \
        k4:2:4:64:kda_segments=-1 sk6:3:6:64:kda_segments=-1 \
        qk8:3:8:64:recompute_qkv=1,recompute_moe=14,kda_segments=-1 \
        c32base:2:1:16 c32k:2:1:16:kda_segments=-1 \
        c32qk:3:2:16:recompute_qkv=1,recompute_moe=14,kda_segments=-1 \
        l16old:2:8:64 l16:2:8:64
fi
mkdir -p results/$tag
fail=0
for spec in "$@"; do
    IFS=: read -r name shard mb rows opts <<< "$spec"
    data=mix_v3_t8192
    base="n_layer=20 kv_ratio=5 ctx=8192"
    [[ $name == l16* ]] && base="ctx=8192"
    if [[ $name == c32* ]]; then
        base="n_layer=20 kv_ratio=5 ctx=32768 doc_mask=1 rope_base=1000000"
        data=cool_v1_t32768
    fi
    file=results/$tag/$name
    echo "[$(date -u)] $spec"
    root="$PWD"
    [[ $name == l16old ]] && root="$PWD/stock"
    PYTHONPATH="$root" python3 "$root/scripts/train.py" $base batch_seqs=$rows micro_seqs=$mb lr=0.002639 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps=29400 \
        ${opts//,/ } --config configs/main.json --data "$PWD/../data/$data" --gpus 4 --shard "$shard" --stop_after "$steps" \
        --eval_n 0 --ckpt_n 0 --sample_n 0 --out "$file.json" >"$file.txt" 2>&1 || fail=1
    grep -E 'steady state|MFU counting active +\(|WARNING|Error|static memory now' "$file.txt" | tail -6
    grep '^step ' "$file.txt" | tail -1
done
exit $fail
