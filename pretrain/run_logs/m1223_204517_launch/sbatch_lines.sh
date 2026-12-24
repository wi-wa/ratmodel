# Slurm submissions of run m1223_204517 (sacct SubmitLine; run from the frozen code folder $PROJECT/pretrain/run23_code_35a5b43d53)

# job 3412534, submitted 2026-12-23T21:45:20, time limit 04:00:00
sbatch --parsable --job-name=m1223_204517 --dependency=singleton --nodes=1 --gpus=4 --gpus-per-node=4 --cpus-per-task=64 --mem=640G --time=04:00:00 --output=$PROJECT/pretrain/claude/logs/slurm-%j.out scripts/run.sbatch python3 scripts/run23/phase.py $WORK/pretrain-claude/ckpt/m1223_204517

# job 3417545, submitted 2026-12-24T08:06:37, time limit 2-18:00:00
sbatch --parsable --account=$ACCOUNT --partition=accel --job-name=m1223_204517 --nodes=1 --gpus=4 --gpus-per-node=4 --cpus-per-task=64 --mem=640G --time=66:00:00 --output=$PROJECT/pretrain/claude/logs/slurm-%j.out scripts/run23/long.sh $WORK/pretrain-claude/ckpt/m1223_204517 3412534

# job 3417546, submitted 2026-12-24T08:06:37, time limit 2-18:00:00
sbatch --parsable --account=$ACCOUNT --partition=accel --job-name=m1223_204517 --dependency=singleton --nodes=1 --gpus=4 --gpus-per-node=4 --cpus-per-task=64 --mem=640G --time=66:00:00 --output=$PROJECT/pretrain/claude/logs/slurm-%j.out scripts/run23/long.sh $WORK/pretrain-claude/ckpt/m1223_204517 3417545

# 3412534 was the first job of the original chain of 4-hour singleton jobs (19 further jobs, cancelled 24 Dec 08:06
# when the chain was replaced by one long job). 3417545 (long.sh) waits for 3412534's next checkpoint, cancels it and
# resumes; 3417546 is a spare behind it. Each job runs scripts/run23/phase.py <ckpt dir>, which reads phases.json.
