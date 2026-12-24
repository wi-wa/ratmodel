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

## The data: Hugging Face commit

The corpora were built from the dataset `Ambulare/ratmodel` by `scripts/run23/hf_fetch.sh`, which downloads
`resolve/main` and checks each file against `scripts/run23/hf_files.tsv` (path, size, sha256). Established on 24 Dec
2026 by comparing the dataset's file trees (path, size, LFS sha256) with `hf_files.tsv`:
- `r23_main_t8192` and `r23_sft_t32768` (download job 3410861, 23 Dec 18:01-18:12 UTC; merge 18:20-18:24 UTC): commit
  `499ff64e14ef` ("Add four billion quality-selected code and math tokens", 23 Dec 15:23 UTC), the newest commit before
  the download. Its tree holds all 289 files of the list except the two of `data/dialogues/`, every one equal in size and
  sha256, and no other file under `data/`.
- `r23_cool_t32768` (rebuilt with the dialogues, job 3412211, 23 Dec 19:59 UTC): commit `80cd6a8a41c1` ("Add
  data/dialogues", 23 Dec 19:58 UTC): all 291 files equal, nothing else under `data/`.
Later commits (models/, `data/articles_unaudited/`, the dataset card) change none of the listed files: at `cc06ccf0e296`
(24 Dec 12:31 UTC) all 291 are still equal. The corpora's `stats.json` and `SHA256SUMS` are in
`../../results/corpora/r23_*/` (the build folder in `stats.json` written as `$WORK`).

Hub head since 24 Dec 16:37 UTC: `7ca49cf75dc5` ("Add held-out validation sets (tokenized) and the RL benchmark data"). It
added `heldout_tokenized/` (the six published held-out sets of the corpora, 12 files byte-identical to mix_v3_t8192's and
the r23 corpora's, plus README.md and SHA256SUMS) and `data/rl/lwbench.jsonl` (16.5 MB), and changed only `README.md` and
`.gitattributes` otherwise; the 291 files of the build are unchanged. The 14 `heldout_tokenized/` files are now in
`scripts/run23/hf_files.tsv` (305 lines; the December download was the first 291). The agentic held-out sets are not on the Hub
(3 traces hold the client IP address of the machine that ran the web-agent episodes); they stay with the corpora on Olivia.
