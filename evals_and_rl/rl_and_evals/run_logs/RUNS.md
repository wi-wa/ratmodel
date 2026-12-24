# RL and evaluation runs

One row per packed `log.jsonl`. Rewards are the mean over the first and the last 4 logged steps; the evaluation is the last one in the log (near-greedy, mean over the environments). `runs.json` has the same with the rewards per environment.

| Date | Run | Copy | Environments | Steps | lr | Passes | Reward first 4 | Reward last 4 | Eval greedy |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 2026-12-09 | `rl_math_v1` | vps |  | 65 |  |  | 0.308 | 0.435 | 0.306 |
| 2026-12-10 | `full1024` | olivia |  | 2 |  |  | 0.268 | 0.268 | 0.202 |
| 2026-12-10 | `full1280` | olivia |  | 2 |  |  | 0.260 | 0.260 | 0.220 |
| 2026-12-10 | `mix_smoke` | vps |  | 2 |  |  | 0.091 | 0.091 |  |
| 2026-12-10 | `mix_smoke2` | vps |  | 2 |  |  | 0.096 | 0.096 |  |
| 2026-12-10 | `rl_calc_r8` | olivia |  | 29 |  |  | 0.347 | 0.582 | 0.260 |
| 2026-12-10 | `rl_calc_v1` | vps |  | 57 |  |  | 0.294 | 0.537 | 0.250 |
| 2026-12-10 | `rl_mix_ppo2` | vps |  | 28 |  |  | 0.085 | 0.309 |  |
| 2026-12-10 | `rl_mix_v2` | olivia |  | 54 |  |  | 0.106 | 0.428 |  |
| 2026-12-10 | `shell_smoke` | olivia |  | 2 |  |  | 0.047 | 0.047 | 0.125 |
| 2026-12-10 | `smoke1` | olivia |  | 2 |  |  | 0.248 | 0.248 | 0.160 |
| 2026-12-10 | `smoke_r8` | olivia |  | 2 |  |  | 0.258 | 0.258 | 0.125 |
| 2026-12-10 | `tasks_smoke` | olivia |  | 2 |  |  | 0.003 | 0.003 | 0.000 |
| 2026-12-11 | `rl_lr1e4` | olivia | calc,tasks,lwbench | 64 | 0.0001 | 1 | 0.084 | 0.422 |  |
| 2026-12-11 | `rl_lr2e4` | olivia | calc,tasks,lwbench | 64 | 0.0002 | 1 | 0.087 | 0.461 |  |
| 2026-12-11 | `rl_lr4e4` | olivia | calc,tasks,lwbench | 64 | 0.0004 | 1 | 0.092 | 0.465 |  |
| 2026-12-11 | `rl_master_v1` | olivia | shell,tasks,lwbench | 16 | 0.0005 | 1 | 0.051 | 0.356 |  |
| 2026-12-11 | `rl_modal_p1` | vps | shell,tasks,lwbench | 37 | 0.0005 | 1 | 0.052 | 0.226 |  |
| 2026-12-11 | `rl_modal_p2` | vps | shell,tasks,lwbench | 64 | 0.0005 | 2 | 0.049 | 0.372 |  |
| 2026-12-11 | `smoke_modal` | vps |  | 2 |  |  | 0.109 | 0.109 |  |
| 2026-12-11 | `smoke_shell` | olivia | shell,tasks,lwbench | 2 | 0.0005 | 1 | 0.052 | 0.052 |  |
| 2026-12-12 | `bt_base_box` | vps |  | 1 |  |  | 0.049 | 0.049 |  |
| 2026-12-12 | `bt_base_cur` | vps |  | 1 |  |  | 0.078 | 0.078 |  |
| 2026-12-12 | `bt_r1_box` | olivia |  | 55 |  |  | 0.051 | 0.427 |  |
| 2026-12-12 | `bt_r1_box` | vps |  | 59 |  |  | 0.051 | 0.406 |  |
| 2026-12-12 | `bt_r1_cur` | olivia |  | 55 |  |  | 0.051 | 0.427 |  |
| 2026-12-12 | `bt_r1_cur` | vps |  | 59 |  |  | 0.051 | 0.423 |  |
| 2026-12-12 | `ev_rl` | vps |  | 0 |  |  |  |  | 0.376 |
| 2026-12-12 | `ev_sft` | vps |  | 0 |  |  |  |  | 0.222 |
| 2026-12-12 | `r1_2xlr` | olivia | shell,tasks,lwbench | 27 | 0.001 | 1 | 0.060 | 0.332 |  |
| 2026-12-12 | `rl_modal_r1` | vps | shell,tasks,lwbench | 115 | 0.0005 | 1 | 0.051 | 0.452 |  |
| 2026-12-13 | `ct_base` | olivia | chat | 1 | 0.0003 | 1 | 0.085 | 0.085 |  |
| 2026-12-13 | `ct_rl` | olivia | chat | 1 | 0.0003 | 1 | 0.135 | 0.135 |  |
| 2026-12-13 | `mix4_smoke` | olivia | shell,tasks,lwbench,chat | 2 | 0.0003 | 1 | 0.079 | 0.079 |  |
| 2026-12-14 | `r2_mix4` | olivia | shell,tasks,lwbench,chat | 64 | 0.0003 | 1 | 0.074 | 0.442 |  |
| 2026-12-14 | `r3_smoke` | olivia | shell,tasks,lwbench,chat | 2 | 0.0002 | 1 | 0.079 | 0.079 |  |
| 2026-12-16 | `r3_mix4` | olivia | shell,tasks,lwbench,chat | 115 | 0.0002 | 1 | 0.071 | 0.459 |  |
| 2026-12-16 | `r3_mix4_2pass` | olivia | shell,tasks,lwbench,chat | 81 | 0.0002 | 2 | 0.076 | 0.440 |  |
| 2026-12-24 | `eval_r3_mix4` | olivia | shell,tasks,lwbench,chat | 115 | 0.0002 | 1 | 0.071 | 0.459 | 0.432 |
| 2026-12-24 | `eval_r3_mix4_2pass` | olivia | shell,tasks,lwbench,chat | 81 | 0.0002 | 1 | 0.076 | 0.440 | 0.366 |
| 2026-12-24 | `eval_sft` | olivia | shell,tasks,lwbench,chat | 0 | 0.0002 | 1 |  |  | 0.049 |
