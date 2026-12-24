# birget: logs of smoke tests and code tests, and the one-off scripts that ran them

These 37 files existed only on birget. They were in the code snapshot folders of the training folder there
(`claude_sft`, `claude_sft2`, ...): each snapshot was the copy of this code that one run or one test used. The
snapshot folders on birget are deleted in the clean-up of December 2026; these files were copied here first. The logs
of the real runs are in the other folders of `run_logs/`.

The folders and file names are the ones on birget. The scripts are kept as they were run and are not maintained: they
call the code of their snapshot, and their paths are from the time when the training folder on birget was
`experiments/pretrain`.

| folder | date (2026) | what |
| --- | --- | --- |
| `claude_sft/` | 30 Nov | SFT v1. `sft_render_check.py` compares the SFT renderer with the chat template of the mwdf project. `logs/bad/` holds the first two test runs (lr factor 0.01 and 0.03, from step 18,000 of m1130_005049). Each has the settings row and the first evaluation, and no step. The test runs that replaced them (lr factor 0.1 and 0.3) are `sft_test_lr01` and `sft_test_lr03` among the SFT logs. |
| `claude_sft2/` | 30 Nov | SFT v2. `sft2_birget.sh` ran four checks, a 20-step smoke test on 2 GPUs and then the run `sft2b_lr01`. `logs/sft2_check_*.txt` are the outputs of the four checks (each ends with "ok") and `logs/sft2_smoke.*` is the smoke test. `scripts/check_fast_decode.py` checks the fast decoder against the reference decoder; the snapshots of v3, v4 and v5 had the same file. `logs/gsm8k_speed/` times GSM8K on one checkpoint (`sft_step_2172.pt`, 256 problems, twice): fp32 took 35 s and 34 s with 34 correct, bf16 took 20 s and 18 s with 36 correct. |
| `claude_sft3/`, `claude_sft4/`, `claude_sft5/` | 1 and 2 Dec | The 20-step smoke tests (4 GPUs, 64 rows per step) that `scripts/sft3_birget.sh`, `sft4_birget.sh` and `sft5_birget.sh` ran before the runs `sft3_lw`, `sft4_lw` and `sft5_lw`. |
| `claude_dev6/` | 7 Dec | Code tests on a small sample of the data. Five runs of 20 steps: `dev_base`, `dev_wd`, `dev_ctx8k`, `dev_loop4`, `dev_mtp2`. `dev_mtp` started twice and has no step. `dev_A` and `dev_B` test checkpoints: `dev_A` ran 8 steps and saved at steps 4 and 8, `dev_B` resumed from step 4 and ran to step 8. The step logs have no settings row, so the names are the only record of what each run changed. |
| `cool/dev/` | 8 Dec | Test of the cooldown code. `t1.sh` runs to step 2,945, resumes to step 2,950, then starts a third time with nothing left to do; `logs/t1.jsonl` is its log. `t_unpad.py` checks the row packing of `scripts/train.py` on random document lengths. |
| `claude_sftdev/` | 9 Dec | Tests before the SFT run m1209_073133. `birget_test.sh`: from the cooldown's step 29,361 with its optimizer state, the held-out evaluation at the start, 6 steps and a checkpoint, then a resume for 2 more steps (`logs/sft_test.jsonl`). `birget_test2.sh`: from the cooldown's last step 31,308, the evaluation and the samples at the start, then 2 steps (`logs/sft_test2.jsonl`). |

The first row of each SFT step log of v1 to v5 (key `sft`) holds the settings of that run: checkpoint, data, learning
rate and its factor, rows per step, warm-up and decay.

Private details were replaced on 24 Dec 2026 (nothing else changed): the user's folder on birget's `/data` -> `$BIRGET_DATA`,
its `experiments/ratmodel` -> `$BIRGET_ROOT` (the pretrain README, "Local values").

## `job_logs/`: what 98 jobs on birget printed (25 Nov to 9 Dec), added on 24 Dec 2026

Each file is the output of one job as birget's job runner saved it: the first and the last line are the runner's
(start time and folder, end time and exit code), the rest is what the job printed. These 98 had no copy in this
repository. Not repeated here: the outputs of the m-runs (`../logs/<run>.out.xz` holds the same text). For the SFT runs
v1 to v5 the step logs are in `../results/sft/`; `job_logs/` adds everything else those runs printed, with their samples.
The files are packed with xz; `job_logs/SHA256SUMS` lists them as they are after unpacking.

| date (2026) | folder on birget | names | what |
| --- | --- | --- | --- |
| 25 Nov | `pretrain_nemotron` | `nemo-*`, `tok-train*`, `tok2-prep*`, `modal-upload` | downloading and cutting the Nemotron-CC web corpus (10B tokens), training its two tokenizers, uploading the result to Modal |
| 25 and 26 Nov | `pretrain_modal`, `pretrain` | `modal-test*`, `modal-smoke`, `ckpt-fetch`, `mix-modal-put`, `bigram-put` | first test runs on Modal and the uploads for them |
| 26 Nov | `pretrain_eval` | `bpb-*`, `away-eval`, `ours-eval`, `del-eval` | bits per byte of public models (GPT-2, SmolLM2, Pythia, Qwen3.5-2B-Base and others) and of our checkpoint of step 18,600 on the same rows |
| 26 Nov | `pretrain_mix`, `pretrain/claude` | `mix-*`, `bigram-count` | building `mix_v1_tok32k` and counting its bigrams |
| 26 and 27 Nov | `pretrain/claude` | `*-check`, `*-diag*`, `*-prof`, `kda-ck` | checks, diagnostics and speed profiles of the model code while the architecture was tuned; the name is the variant under test |
| 30 Nov to 2 Dec | `pretrain/claude_sft` to `claude_sft5` | `sft_lr0*`, `sft_test_lr0*`, `sft2b_lr01`, `sft3_lw`, `sft4_lw`, `sft5_lw` | everything the SFT runs v1 to v5 printed |
| 30 Nov to 2 Dec | the same | `gsm_*`, `v?_gsm_*`, `fastdec_check`, `v*_samples`, `v?_on_mix?`, `v5_mid_eval`, `sft?_prep` | GSM8K with the last and with averaged checkpoints, decoder checks, samples, evaluation on the other SFT mixes, data preparation |
| 6 to 9 Dec | `pretrain/stats`, `pretrain/mix3`, `pretrain/cool` | `article_stats`, `mix3_*`, `cool_*`, `sft_build` | building `mix_v3`, the cooldown corpus and the SFT corpus |
| 7 to 9 Dec | `pretrain/claude_dev6` and others | `dev_*`, `chaintest`, `sampletest`, `samples2940`, `sft_test`, `sft_test2`, `ckpt_copy` | the code tests before the run m1209_073133 (their step logs are in `claude_dev6/` and `claude_sftdev/` above) |

Private details were replaced in these files as well (nothing else changed): the user's folder on birget's `/data` ->
`$BIRGET_DATA`, links to Modal apps -> `<Modal app link>`.
