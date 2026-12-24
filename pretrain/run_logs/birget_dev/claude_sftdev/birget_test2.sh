#!/bin/bash
# SFT sampler/eval test on birget, 2 A100 (9 Dec 2026): from the cooldown's final step_31308.pt, SFT schedule as the real
# run; start eval (sets_loss), start samples (SFT prompts, sampled only, stop at <end_of_turn>), 2 steps
cd /data/students/wiwal2741/experiments/pretrain/claude_sftdev
C=/data/students/wiwal2741/experiments/pretrain/ckpt/sft_test2
S0=31308; E=33208; DS=$((E - 9900))
scripts/run.sh python3 scripts/train.py --config results/m1208_161822.config.json ctx=32768 batch_seqs=16 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps=$E decay_start=$DS lr_floor=0.01 lr_steps=29400 lr_rows=64 doc_mask=1 rope_base=1000000 micro_tokens=32768 --gpus 2 --eval_n 8 --sample_n 8 --data /data/students/wiwal2741/experiments/pretrain/data/sft_v1_t32768 --ckpt_dir $C --resume --data_start $S0 --log logs/sft_test2.jsonl --eval_at_start --stop_after $((S0 + 2)) && echo "=== done"
