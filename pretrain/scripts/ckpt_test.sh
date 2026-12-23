#!/bin/bash
# Checkpoint and resume: 4 steps and a checkpoint, then a second process resumes and runs steps 4 to 7
# (scripts/oj <name> 10 bash scripts/ckpt_test.sh). The losses of the resumed steps must continue the first four.
C=$(mktemp -d)
rm -f logs/ckpt_b.jsonl
echo "######## B: 4 steps, checkpoint, resume to 8"; python3 scripts/train.py --config configs/main.json --sample_n 0 --eval_n 0 --stop_after 4 --warm 1 --log logs/ckpt_b.jsonl --ckpt_dir $C total_steps=200 warmup_steps=4 2>&1 | grep "^step" | cut -c1-60
python3 scripts/train.py --config configs/main.json --sample_n 0 --eval_n 0 --stop_after 8 --warm 1 --log logs/ckpt_b.jsonl --ckpt_dir $C --resume total_steps=200 warmup_steps=4 2>&1 | grep "^step\|resumed\|Error\|error\|Traceback\|line " | cut -c1-200
rm -rf $C
