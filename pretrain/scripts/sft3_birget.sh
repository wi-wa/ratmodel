#!/bin/bash
# birget, 4 A100 (GPUS): a 20-step smoke test, then the SFT v3 run sft3_lw (SFT mix 2: README "SFT v3")
# 64 rows per step = 4 GPUs x 16, micro-batches of 8 (two per step)
. "$(dirname "$(readlink -f "$0")")/local.sh"; need RATMODEL_BIRGET_ROOT     # birget's ratmodel folder (scripts/local.env)
cd $RATMODEL_BIRGET_ROOT/train/claude_sft3
export CUDA_VISIBLE_DEVICES=$GPUS
P=$RATMODEL_BIRGET_ROOT/train
CK=$P/ckpt/m1130_005049/step_20000.pt; DATA=$P/data/sft_mix2
fail() { echo "STOPPED: $1"; exit 1; }
echo "================ smoke test (4 GPUs, 20 steps)"
rm -f logs/sft3_smoke.jsonl
scripts/run.sh python3 scripts/sft.py --gpus 4 --rows 64 --ckpt $CK --data $DATA --stop_after 20 --eval_every 10 --new_tokens 24 --log logs/sft3_smoke.jsonl > logs/sft3_smoke.txt 2>&1 || { tail -30 logs/sft3_smoke.txt; fail smoke; }
grep -v "^  >>\|greedy\|sampled" logs/sft3_smoke.txt | tail -30
echo "================ the run"
exec scripts/run.sh python3 scripts/sft.py --gpus 4 --rows 64 --ckpt $CK --data $DATA --log logs/sft3_lw.jsonl --ckpt_dir $P/ckpt/sft3_lw
