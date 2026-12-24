# How the December run m1223_204517 was started

- `configs_m1223_204517.json`: the config file the run was given (`--config configs/m1223_204517.json` in the frozen code
  folder, commit 35a5b43). Same content as the tracked `../../results/m1223_204517.config.json`.
- `phases.json`: the full argv of the main phase and the cooldown, as `scripts/run23/phase.py` runs them (from the run's
  checkpoint folder). `--job_minutes` is 3945 since 24 Dec 08:06, when the chain of 4-hour jobs was replaced by one long job.
- `phases.json.chain4h`: the file as launched (23 Dec 20:45), `--job_minutes 225` for 4-hour jobs; the only difference.
- `sbatch_lines.sh`: the Slurm submissions (the first 4-hour job, the long job, its spare); the scripts are
  `scripts/run.sbatch` and `scripts/run23/long.sh` on main. Launcher: `scripts/run23/launch_run.py`.
- Resolved settings: the run's entry in `../../results/live_runs.json` ("cfg", "overrides").

Replaced strings (private details): the cluster project paths `/cluster/projects/<project id>/<user>` -> `$PROJECT` and
`/cluster/work/projects/<project id>/<user>` -> `$WORK`, the Slurm account (project id) -> `$ACCOUNT`, the user name ->
`$USER`. Nothing else was changed. The same placeholders are used across the repository; the real values are in the git-ignored
`scripts/local.env` (the pretrain README, "Local values").
