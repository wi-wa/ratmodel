#!/bin/bash
# HISTORICAL (marked 24 Dec 2026): this script is the December run's 4-GPU resume test (23 Dec 2026, job 3410877). It trains on the first run's corpus
# mix_v3_t8192 (still on Olivia) in its own checkpoint folder; not part of the run.
# resume20.sh: the fast20 path (20 layers, 8k, MTP, --shard 2, 4 GPUs) across checkpoints and jobs, and the switch to the
# cooldown path (32k, fast20=0, --shard 3, doc_mask) from its checkpoint. Real model, small batches.
#   A   10 steps unbroken
#   B   stop_after=5 (checkpoint step_5), then a new process with --resume to step 10, a sample at the end
#   C   --job_minutes set to stop after about 5 steps (fresh JOB_T0), then --resume to step 10 with a held-out evaluation
#   D   from B's step_5.pt: the cooldown settings on r23_cool_t32768 (--data_start 5), 4 steps, eval at start
# Steps 6-10 of B and C must equal A's to 1e-4.
cd "$(dirname "$(readlink -f "$0")")/../.."
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
export PYTORCH_ALLOC_CONF=expandable_segments:True
P=$RATMODEL_PROJECT/pretrain/data
CK=$RATMODEL_WORK/pretrain-claude/ckpt/dev23_resume
R=results/run23
rm -rf $CK; mkdir -p $CK/a $CK/b $CK/c $CK/d $R
M="n_layer=20 kv_ratio=5 micro_seqs=4 fast20=1 kda_segments=-1 rope_base=1000000 ctx=8192 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 warmup_steps=2"
NOS="--visualization_sample2= --visualization_sample3= --visualization_sample4= --visualization_sample6= --visualization_sample7= --visualization_sample8="
T="--config configs/main.json --data $P/mix_v3_t8192 --gpus 4 --shard 2"
run() { tag=$1; shift; echo "================ $tag: $*"; python3 scripts/train.py "$@" > $R/rs_$tag.txt 2>&1; echo "exit $?"; grep -v "^step \|^  " $R/rs_$tag.txt | tail -12; grep "^step " $R/rs_$tag.txt | tail -12; }
run A $M batch_seqs=32 total_steps=10 $T --eval_n 0 --ckpt_n 0 --sample_n 0 --log $R/rs_A.jsonl
run B1 $M batch_seqs=32 total_steps=10 $T --eval_n 0 --ckpt_n 0 --sample_n 0 --stop_after 5 --ckpt_dir $CK/b --log $R/rs_B.jsonl
ls -la $CK/b
run B2 $M batch_seqs=32 total_steps=10 $T --eval_n 0 --ckpt_n 0 --sample_n 1 $NOS --diag 8 --resume --ckpt_dir $CK/b --log $R/rs_B.jsonl
JM=$(python3 -c "
import json
t=[json.loads(l) for l in open('$R/rs_A.jsonl')]; t=[r for r in t if 'step' in r and 't' in r]
print(round(t[4]['t']/60+0.05, 3))")
echo "C1 job_minutes $JM"
export JOB_T0=$(date +%s); run C1 $M batch_seqs=32 total_steps=10 $T --eval_n 0 --ckpt_n 0 --sample_n 0 --job_minutes $JM --ckpt_dir $CK/c --log $R/rs_C.jsonl
ls -la $CK/c
run C2 $M batch_seqs=32 total_steps=10 $T --eval_n 1 --ckpt_n 0 --sample_n 0 --resume --ckpt_dir $CK/c --log $R/rs_C.jsonl
ln $CK/b/step_5.pt $CK/d/step_5.pt
CM="n_layer=20 kv_ratio=5 micro_seqs=2 fast20=0 kda_segments=-1 recompute_qkv=1 recompute_moe=14 doc_mask=1 rope_base=1000000 ctx=32768 lr=0.0026390 weight_decay=0.3 mtp=1 bias_rate=0.003 warmup_steps=2"
run D $CM batch_seqs=16 total_steps=9 --config configs/main.json --data $P/r23_cool_t32768 --gpus 4 --shard 3 --data_start 5 --eval_at_start --eval_n 1 --ckpt_n 0 --sample_n 1 $NOS --resume --ckpt_dir $CK/d --log $R/rs_D.jsonl
python3 - <<'PY'
import json
def steps(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if "step" in r and "loss" in r: out[r["step"]] = (r["loss"], r.get("mtp_loss"))
    return out
A = steps("results/run23/rs_A.jsonl")
for k in "BC":
    X = steps(f"results/run23/rs_{k}.jsonl")
    worst = max(abs(X[s][0] - A[s][0]) for s in X if s in A)
    print(k, "steps", sorted(X), "max |loss - A| =", f"{worst:.2e}", "PASS" if worst < 1e-4 else "FAIL")
    for s in sorted(X): print("  ", s, A.get(s), X[s])
PY
rm -rf $CK
