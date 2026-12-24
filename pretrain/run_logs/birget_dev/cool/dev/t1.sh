#!/bin/bash
# cooldown code test on birget: 2 runs (stop at 2945, then resume to 2950), then a third that has nothing to do
cd /data/students/wiwal2741/experiments/pretrain/cool/dev
A="python3 scripts/train.py --config results/m1207_145816.config.json --log logs/t1.jsonl ctx=8192 batch_seqs=16 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 total_steps=2950 decay_start=2940 lr_floor=0.2 lr_steps=29400 lr_rows=64 doc_mask=1 rope_base=1000000 micro_tokens=32768 --gpus 2 --eval_n 2 --ckpt_n 1 --sample_n 1 --data /data/students/wiwal2741/experiments/pretrain/data/mix_v3s2_t8192 --ckpt_dir ckpt_test --resume --data_start 2940"
CUDA_VISIBLE_DEVICES=4,6 scripts/run.sh $A --eval_at_start --stop_after 2945 && echo "=== PART 2" && \
CUDA_VISIBLE_DEVICES=4,6 scripts/run.sh $A && echo "=== PART 3" && CUDA_VISIBLE_DEVICES=4,6 scripts/run.sh $A
