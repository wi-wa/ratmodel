#!/bin/bash
# stab_g.sh: a short stability run of the December run's real configuration (r23_main_t8192, 128 rows of 8k, peak lr by
# the rule with its 100 warm-up steps, fast20, --shard 2) on 2 GPUs (micro-batch 2 rows: the 4-GPU run's 4 do not fit with
# half as many expert shards), for MIN minutes of training; diagnostics (block output rms, routing) every 50 steps.
#   sbatch --account=$ACCOUNT --gpus=2 --cpus-per-task=32 --mem=320G -t 0:50:00 --job-name=d23stab scripts/run.sbatch bash scripts/run23/stab_g.sh
cd "$(dirname "$(readlink -f "$0")")/../.."
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
export PYTORCH_ALLOC_CONF=expandable_segments:True
export JOB_T0=$(date +%s)
P=$RATMODEL_PROJECT/pretrain/data
R=results/run23; mkdir -p $R
python3 scripts/train.py n_layer=20 kv_ratio=5 kda_segments=-1 rope_base=1000000 lr=0.0026390 weight_decay=0.3 mtp=1 \
  bias_rate=0.003 total_steps=42574 decay_start=31402 lr_floor=0.1 lr_steps=42574 lr_rows=128 ctx=8192 batch_seqs=128 \
  micro_seqs=${MS:-2} fast20=1 --config configs/main.json --log $R/stab2.jsonl --gpus ${G:-2} --data $P/r23_main_t8192 \
  --shard 2 --eval_n 0 --ckpt_n 0 --sample_n 0 --job_minutes ${MIN:-36} --diag 1,50,100,150,200,250,300 > $R/stab2.txt 2>&1
echo "exit $?"; grep -c WARNING $R/stab2.txt; grep -v "^  " $R/stab2.txt | tail -5
