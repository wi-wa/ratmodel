#!/bin/bash
# shardtest.sh: expert sharding (--shard 2) against --shard 1 on 2 GPUs, 16 layers: a checkpoint at step 3 and a sample
# at the end with --shard 2 (run A); resumed from that checkpoint with --shard 2 (B) and with --shard 1 (C).
# Steps 4-6 of A, B and C must agree.
cd "$(dirname "$(readlink -f "$0")")/../.."
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
export MOE_QUACK_TUNED=0          # (tuning at a resume would make A, B and C differ for another reason)
DATA=$RATMODEL_PROJECT/pretrain/data/mix_v3s_t4096
CK=$RATMODEL_WORK/pretrain-claude/ckpt/dev20_shardtest
rm -rf $CK; mkdir -p $CK/b $CK/c results/bench20
BASE="ctx=4096 batch_seqs=16 total_steps=6 mtp=1 warmup_steps=2"
NOS="--visualization_sample2= --visualization_sample3= --visualization_sample4= --visualization_sample5= --visualization_sample6= --visualization_sample7= --visualization_sample8="
echo "================ A: --shard 2, checkpoint at 3 and 6, sample at the end"
python3 scripts/train.py $BASE --config configs/main.json --data $DATA --gpus 2 --shard 2 --eval_n 1 --ckpt_n 2 --ckpt_dir $CK --sample_n 1 $NOS > results/bench20/st_A.txt 2>&1
grep -v "^  " results/bench20/st_A.txt | tail -30
ls -la $CK
ln $CK/step_3.pt $CK/b/step_3.pt; ln $CK/step_3.pt $CK/c/step_3.pt
echo "================ B: resumed, --shard 2"
python3 scripts/train.py $BASE --config configs/main.json --data $DATA --gpus 2 --shard 2 --eval_n 1 --ckpt_dir $CK/b --resume > results/bench20/st_B.txt 2>&1
grep "^step \|val\|resumed\|Error\|error" results/bench20/st_B.txt | tail -12
echo "================ C: resumed, --shard 1"
python3 scripts/train.py $BASE --config configs/main.json --data $DATA --gpus 2 --shard 1 --eval_n 1 --ckpt_dir $CK/c --resume > results/bench20/st_C.txt 2>&1
grep "^step \|val\|resumed\|Error\|error" results/bench20/st_C.txt | tail -12
echo "================ A steps"
grep "^step " results/bench20/st_A.txt
rm -rf $CK
