#!/bin/bash
# bench20.sh <tag> <steps> [name:overrides ...]: speed of the 16- and 20-layer models in one job (speed is only comparable
# inside one job). Production settings of the mix_v3 run: 8k rows, 64 per step, MTP, 4 GPUs (sharded Muon step).
cd "$(dirname "$(readlink -f "$0")")/../.."
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
tag=$1; steps=$2; shift 2
DATA=$RATMODEL_PROJECT/pretrain/data/mix_v3_t8192
BASE="ctx=8192 batch_seqs=64 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps=29400"
mkdir -p results/bench20
for spec in "$@"; do
    name=${spec%%:*}; ov=${spec#*:}; ov=${ov//,/ }
    data=$DATA                                   # (a token data=<corpus> in the overrides: another corpus of pretrain/data)
    if [[ " $ov " == *" data="* ]]; then d=${ov##*data=}; d=${d%% *}; data=$RATMODEL_PROJECT/pretrain/data/$d; ov=${ov/data=$d/}; fi
    echo "================ $name: $ov"
    python3 scripts/train.py $BASE $ov --config configs/main.json --data $data --gpus 4 --stop_after $steps \
        --eval_n 0 --ckpt_n 0 --sample_n 0 --out results/bench20/${tag}_$name.json $EXTRA > results/bench20/${tag}_$name.txt 2>&1
    grep -v "^step " results/bench20/${tag}_$name.txt | tail -45; grep "^step " results/bench20/${tag}_$name.txt | tail -4
    python3 - "results/bench20/${tag}_$name.json" <<'PY'
import json, sys
try: r = json.load(open(sys.argv[1]))
except Exception as e: print("no summary:", e); sys.exit()
print({k: r[k] for k in r if k not in ("profile", "opt_profile", "config", "log", "data")})
PY
done
