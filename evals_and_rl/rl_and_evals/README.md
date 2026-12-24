# rl_and_evals

Reinforcement learning on the ratmodel SFT checkpoint and its evaluations: `rl/` (sampler, adapters, environments),
`scripts/` (trainer `rl_train.py`, tests, page builder), `prompts/`, `master_config.json` (the settings every run
starts from). `scripts/rl_train.py --help` lists the options.

## Private values of a machine

No tracked file names the cluster account, the user or their folders. The shell scripts read them from the
environment, or from the git-ignored file `.env.local` in this folder (`scripts/env.sh` loads it):

```
PROJECT=...       # Olivia: this user's folder in the project area (code, containers, tokenizer)
WORK=...          # Olivia: this user's folder in the work area (checkpoints, run output, Slurm logs)
ACCOUNT=...       # Olivia: the Slurm account
BIRGET_ROOT=...   # birget: the ratmodel experiments folder
BIRGET_VENV=...   # birget: the Python environment with the sampler's packages
```

A script that needs a value that is not set stops and names the variable.

## Running on Olivia

The code is copied to `$PROJECT/rl_and_evals/code` together with `.env.local`. Jobs are submitted with
`scripts/submit.sh`, which gives `sbatch` the account and the log file (`$WORK/rl_and_evals/logs/<name>-<job>.out`) and
passes `PROJECT` and `WORK` on to the job:

```
cd $PROJECT/rl_and_evals/code
scripts/submit.sh -J <run> -t 04:00:00 scripts/olivia.sbatch \
    python3 scripts/rl_train.py --out $WORK/rl_and_evals/out/<run> --steps 64 --resume
```

`scripts/run.sh <command>` runs a command in the software of the machine it is on (the container on Olivia, the
virtual environment on birget). `scripts/rl_publish.sh <run> olivia` fetches a run's log and builds its page.
`scripts/olivia_oneoff/` holds job scripts of single tests, kept for the record.
