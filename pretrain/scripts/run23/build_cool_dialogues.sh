#!/bin/bash
# (Give --account=$ACCOUNT --output=$WORK/run23/logs/%x-%j.out on the sbatch line: scripts/local.env has the values.)
#SBATCH --partition=small
# The dialogues (on Hugging Face after the main corpus was built): tokenize them and rebuild only the cooldown corpus with
# them (3 passes, as they are not in the main phase), then its steps.
#   sbatch --account=$ACCOUNT --output=$WORK/run23/logs/%x-%j.out --job-name=r23-dial -c 32 --mem=400G -t 2:00:00 scripts/run23/build_cool_dialogues.sh
cd "${SLURM_SUBMIT_DIR:?submit from the code folder}"
. scripts/local.sh; need RATMODEL_PROJECT RATMODEL_WORK      # Olivia's folders (scripts/local.env)
PY=$RATMODEL_PROJECT/pretrain/tools/venv_x86/bin/python
D=$RATMODEL_PROJECT/pretrain/data
$PY -u scripts/run23/build.py tok dialogues --workers 16 || exit 1
$PY -u scripts/run23/build.py merge --only cool --no_dialogues_in_main || exit 1
$PY -u scripts/run23/steps.py $D/r23_cool_t32768 32768 1 32
