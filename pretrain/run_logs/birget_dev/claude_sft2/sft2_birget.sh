#!/bin/bash
# birget, GPUs 0 and 3: checks on the first, a 20-step smoke test on both, then the SFT v2 run (only if everything passed)
cd /data/students/wiwal2741/experiments/pretrain/claude_sft2
export CUDA_VISIBLE_DEVICES=0,3
P=/data/students/wiwal2741/experiments/pretrain
CK=$P/ckpt/m1130_005049/step_20000.pt; DATA=$P/data/sft_mix1
fail() { echo "STOPPED: $1"; exit 1; }
for c in check_docs check_kda check_recompute check_sample; do
  echo "================ $c"
  CUDA_VISIBLE_DEVICES=0 scripts/run.sh python3 scripts/$c.py > logs/sft2_$c.txt 2>&1; tail -8 logs/sft2_$c.txt
  [ "$(grep -v '^\s*$' logs/sft2_$c.txt | tail -1)" = "ok" ] || fail "$c"
done
echo "waiting for the data copy"; until [ -f $DATA/train.npz ] && [ -f $DATA/val_kimi.npz ] && [ -f $DATA/val_mwdf.npz ] && [ -f $DATA/stats.json ]; do sleep 20; done
echo "================ smoke test (2 GPUs, 20 steps)"
rm -f logs/sft2_smoke.jsonl
scripts/run.sh python3 scripts/sft.py --gpus 2 --ckpt $CK --data $DATA --stop_after 20 --eval_every 10 --new_tokens 24 --log logs/sft2_smoke.jsonl > logs/sft2_smoke.txt 2>&1 || { tail -30 logs/sft2_smoke.txt; fail smoke; }
grep -v "^  >>\|greedy\|sampled" logs/sft2_smoke.txt | tail -30
echo "================ the run"
exec scripts/run.sh python3 scripts/sft.py --gpus 2 --ckpt $CK --data $DATA --log logs/sft2b_lr01.jsonl --ckpt_dir $P/ckpt/sft2b_lr01
