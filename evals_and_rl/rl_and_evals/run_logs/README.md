# Logs of the RL and evaluation runs (December 2026)

The metrics of every RL and evaluation run on the v0 SFT checkpoint (`models/v0/sft/step_33208.pt` on the Hub), packed
with xz by `scripts/pack_run_logs.py`. No rollout text and no adapters: the two best adapters are on the Hub under
`models/v0/post_rl`.

| Path | Content |
|---|---|
| `RUNS.md`, `runs.json` | index: one row per log (date, environments, steps, learning rate, rewards, last evaluation) |
| `olivia/<run>/` | files from the run folders on Olivia (`$WORK/rl_and_evals/out/<run>`) |
| `vps/<run>/` | files from the results folder of the control machine: runs on birget and Modal, and copies that differ from Olivia's. A file that is the same in both places is under `olivia/` only |
| `SHA256SUMS` | SHA-256 of every file before compression (`xz -dc file.xz \| sha256sum`) |

Per run:

- `log.jsonl`: one JSON line per training step (`"kind": "step"`) and per evaluation (`"kind": "eval"`). A step has
  the reward, accuracy, share of formatted answers, entropy, lengths, tool use, gradient and timing numbers of that
  step, and under `envs` the same per environment (for `tasks` also the level of every family).
- `config.json`: the settings of the run, where the trainer wrote them (runs from 11 Dec on).
- `prompts.json`: the prompt templates of the run (runs from 13 Dec on).

Also under `vps/`: `bench_v5*.jsonl` (sampler throughput measurements) and `pilot_*.jsonl` (four short
learning-rate pilots of 9 Dec; `pilots/` holds the same four files).

## Notes

- Dates in the index are the day the log was last written.
- `eval_sft`, `eval_r3_mix4` and `eval_r3_mix4_2pass` are the held-out evaluations of 24 Dec. The two adapter
  evaluations start from a copy of the run's log, so their logs repeat the training steps and end with the
  evaluation line; their `config.json` was rewritten by the evaluation and shows 1 pass for the two-pass run.
- `bt_*`, `ct_*`, `*smoke*`, `full*` are tests of a few steps. The `bt_r1_*` and `ct_rl` logs start with the steps of
  the run whose adapter they tested.
- Runs before `r3_mix4` were scored by answer checkers for `lwbench` and `chat` that were corrected on 14 Dec; their
  rewards in these two environments are not comparable with the later runs.
- Nothing was removed from the logs: they hold numbers and short labels only, no rollout text and no benchmark
  questions. No file contained an account name, a cluster path, an e-mail address or an IP address
  (`pack_run_logs.py` stops if one does). The only path in them is the sandbox folder `/home/agent/work` in the tool
  description of `prompts.json`.
