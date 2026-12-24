# birget: RL logs that exist nowhere else (9 and 10 December 2026)

The first RL tests ran on birget. A log of birget that is the same as a file under `../vps/` or `../olivia/` is not
repeated here: the four learning-rate pilots, `bench_v5*`, `mix_smoke`, `rl_calc_v1` and `rl_math_v1`. These 22
files are the rest.

| Files | What |
|---|---|
| `bench_v1`, `bench_v2all`, `bench_v2slots`, `bench_v3`, `bench_v4test` (`.jsonl.xz`) | sampler throughput measurements of 9 Dec, the versions before `../vps/bench_v5*` |
| `rl_mix_ppo2/log.jsonl.xz` | the run of `../vps/rl_mix_ppo2` with one more step: 29 steps, the first 28 lines are the same |
| `calc_smoke`, `calc_smoke2`, `ppo_smoke`, `rl_smoke`, `rl_full1`, `shell_smoke`, `shell_full`, `smoke_new`, `tasks_smoke`, `tt_*`, `tt2_*` | tests of one to three steps |

`SHA256SUMS`: SHA-256 of every file before compression, with paths relative to `run_logs/`. Packed as the other
folders are (xz, nothing removed). No file held an account name, a path, an e-mail address or an IP address. These
files are not in `../RUNS.md` and `../runs.json`.
