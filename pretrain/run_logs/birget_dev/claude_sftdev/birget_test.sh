#!/bin/bash
# SFT test on birget, 2 A100 (9 Dec 2026): the SFT corpus (train_trained.bin) from the cooldown's step_29361.pt with its
# optimizer state; held-out at the start (agentic_asst new), 6 steps, checkpoint; then resume from that checkpoint, 2 more
cd /data/students/wiwal2741/experiments/pretrain/claude_sftdev
C=/data/students/wiwal2741/experiments/pretrain/ckpt/sft_test
S0=29361; E=$((S0 + 1900)); DS=$((E - 9900))
A="python3 scripts/train.py --config results/m1208_161822.config.json ctx=32768 batch_seqs=16 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps=$E decay_start=$DS lr_floor=0.01 lr_steps=29400 lr_rows=64 doc_mask=1 rope_base=1000000 micro_tokens=32768 --gpus ${NG:-2} --eval_n 0 --sample_n 0 --data /data/students/wiwal2741/experiments/pretrain/data/sft_v1_t32768 --ckpt_dir $C --resume --data_start $S0"
echo "=== part 1"; scripts/run.sh $A --log logs/sft_test.jsonl --eval_at_start --stop_after $((S0 + 6)) || exit 1
echo "=== part 2 (resume)"; scripts/run.sh $A --log logs/sft_test.jsonl --stop_after $((S0 + 8)) || exit 1
echo "=== done"
