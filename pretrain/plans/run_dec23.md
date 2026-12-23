# The December run: 20 layers, 288 GPU-hours (plan from master Claude, 23 Dec 2026)

The user approved this plan on 23 Dec 2026 ("Ok to start now") and asked for the run to be started. Their own
words where they set something are quoted. Everything not named here stays as in the last run
(`m1207_145816` -> `m1208_161822` -> `m1209_073133`); if the new model forces another change, make it and say so.

Do the parts in order. Do not stop to ask between them. If something would cost real money or cannot be undone
and you are unsure, write `BLOCKED: <what>` as the first line of STATE.md and carry on with what does not depend on it.

## 0. Your folder moved

- Your folder is now `/root/agents/projects/ratmodel/pretrain` (was `pretrain_and_sft`), your session
  `projects/ratmodel/pretrain`. Your Claude history, `~/viz` pages and `~/runs` logs moved with it; the old page
  and log paths are symlinks to the new ones, so old links still open.
- I stopped `moe-track` and `moe-page-state` for the move. Fix the paths in your scripts and notes, restart both,
  and run your quick tests.
- The repository is new: `github.com/wi-wa/ratmodel`, **public**, fresh history (the old history is archived in
  `/root/archive/ratmodel_old_repo_20261223.git`). Layout: `datacollection/`, `article_synthgen/`,
  `traces_collect_and_filter/`, `pretrain/`, `sft/`, `evals_and_rl/`. `DATA.md` at the root says where each dataset lives.
- Not in git: `user_notes/`, `user_notes_before_27nov/`, every `CLAUDE.md` / `STATE.md` / `AGENTS.md`, logs, results
  (same exceptions as before). Never put a credential, a token or the user's email into a tracked file.
- You may now commit and push yourself, for `pretrain/` and `sft/` only: `git add pretrain sft`, a clear message,
  `git push`. Never force-push, never `git add -A` at the root. Commit the merged code before the run starts and
  record the commit hash in the run's config, so the run can be reproduced from the repository.

## 1. Merge the 23% MFU code

A Codex agent rewrote the 8k path of the 20-layer model in its own copy: `../cdx_pretrain_and_sft`
(read `FAST20.md`, `TUNE.md`, `STATE.md` there). Measured on 4 GH200: 23.15% MFU, 229,082 tokens/s, 4,577 ms per
step at 128 rows of 8,192, micro-batch 4, `--shard 2`, `kda_segments=-1`, `fast20=1`, 98.44 GB peak. Speed
features are off by default. At 32k (16 rows) its earlier version reached 13.35% (132,140 tokens/s) with
`--shard 3 micro_seqs=2 recompute_qkv=1 recompute_moe=14 kda_segments=-1 doc_mask=1 rope_base=1000000`.

- Apply `full.patch` (list in `full.files`; tests in `verify.patch`) in a dev copy first, as you always do, and
  only copy into this folder what has passed. Run your `check_all.sh` and its checks on Olivia.
- Not tested by anyone yet, and required before the run:
  1. **Checkpoint to disk and resume** with `fast20=1`, sharded, 4 GPUs: the steps after the resume equal the
     unbroken run to 1e-4, across a job boundary (`--job_minutes`).
  2. **`doc_mask=1` and `rope_base=1000000` at 8k with `fast20=1`**: does it run, is it correct, what does it cost.
- If you need the Codex agent (questions on its code, a fix), tell me in STATE.md under `FOR MASTER:`; it has
  about a fifth of its weekly limit left, so ask only what you cannot settle yourself.

## 2. The data

Source of truth: the public Hugging Face dataset `Ambulare/ratmodel` (288 JSONL files, 74.75 GB, plain text, no
token arrays). Olivia can reach Hugging Face; birget cannot be reached from the VPS any more, so build the corpora
on Olivia from Hugging Face. Exact counts with our tokenizer (from birget):

| Folder | Documents | Tokens |
|---|---:|---:|
| `data/articles/` | 4,192,497 | 7,087,495,979 |
| `data/raw_data/` (posts with comments) | 238,075 | 818,775,663 |
| `data/pretrain_code_and_math/` (rows have `token_count`, `score`) | 2,850,598 | 4,000,000,000 |
| `data/traces/kimi_k2_7/` | 806,964 | 1,460,241,001 in training format |
| `data/traces/` six agentic sets | 117,320 | 1,833,789,305 in training format |

- **Held-out leak to remove.** 2,885 raw rows have `metadata.held_out = true`. 27,404 articles were generated from
  them and are still in `data/articles/`: drop every article whose `source_id` is a held-out raw row, in all three
  phases. Drop the held-out raw rows themselves from training and keep them as a held-out set.
- The trace files are an export with their own schema (`conversations` / `messages`, `tools`, `stages`,
  `n_tokens`, `redactions`). Render them into the same chat and tool format the cooldown used, and check your
  totals against the two numbers above.
- Article `rank` is a generation counter, not quality. Raw rows have `metadata.priority` (high / standard /
  other); 1,668,669 articles (about 2.8B tokens) come from the 57,768 high-priority sources after the held-out filter.
- Dialogues: the user wants the 22,738 generated dialogues "in pretrain and cooldown" but not in SFT. They are
  not on Hugging Face yet (birget has to upload them to `data/dialogues/`). If they are there when you build the
  main corpus, include them (3 passes); if not, build without them and put them into the cooldown only.
  Facts from birget (23 Dec): one file `data/dialogues/dialogues-00000.jsonl`, 22,738 rows, 27,107,954 content
  tokens (28,245,099 with the 9 Dec chat template; 371,469 turns). Rows have `source_id`, `token_count`, `category`
  and `messages` (a list of role / content, user first). Apply the same held-out filter by `source_id`: 447
  dialogues go, 22,291 stay (26.6M tokens). 1,331 dialogues end on a user turn.

### The mix

| Source | Unique | Main (8k) | Cooldown (32k) | SFT (32k) |
|---|---:|---:|---:|---:|
| Articles | 7.09B | 3 passes, 21.3B | 2.5B, from high-priority sources | 0.2B replay |
| Raw | 0.82B | 4 passes, 3.2B | all of it once, 0.8B | 0.15B replay |
| Code and maths | 4.00B | 2 passes, 8.0B | 0.65B, the top by `score` | 0.05B replay |
| Kimi traces | 1.46B | 2 passes, 2.9B | 0.45B | 0.1B replay |
| Agentic traces | 1.83B | 2 passes, 3.7B | 1.4B | 1.3B, successful only, loss on assistant turns |
| **Total** | 15.2B | **39.1B** | **5.8B** | **1.8B** |

- The user: "two passes across all the data", more passes over the rationalist data, and the cooldown "should
  do a full pass over the raw lesswrong data". Their aims: much rationalist data, no sharp distribution shifts,
  the highest-quality and rationalist data in the cooldown, no forgetting, and the three phases integrated.
- Main: all sources shuffled together, so each source is spread evenly over the whole phase; repeated passes get
  a new shuffle and new packing.
- Cooldown articles: cap the number per source so the 2.5B covers the high-priority sources evenly, and prefer
  articles the main phase saw least recently if that is cheap to do.
- Every source appears in every phase. SFT replay is trained on every token, as last time.
- Held-out sets per source (articles, raw, code and maths, Kimi, agentic, agentic assistant turns), evaluated in
  all three phases and comparable with the last run's sets where that is possible.

## 3. Model and schedule

- Model as benchmarked: 20 layers, width 1,280, layers 5-14 looped 3 times (40 passes), 256 experts of width 320,
  top 8, 10 query heads on 2 key-value heads (`kv_ratio=5`), MTP head. 666.5M flop parameters.
- 128 rows of 8,192 per step in the main phase; 32 rows of 32,768 in cooldown and SFT (the same tokens per step).
- Steps (from the token counts above; recompute from your built corpora): main about 37,260, cooldown about
  5,530, SFT about 1,720.
- Learning rate, the user: "anneal down to 0.1 frac. Then down from 0.1 peak to 0.01 peak over sft."
  Peak by your batch rule for 128 rows of 8,192. Warm-up as last time, constant at peak until 85% of the main
  steps, then one linear decay through the end of the cooldown to 0.1 of peak (about 0.5 of peak at the switch
  to 32k). SFT continues 0.1 -> 0.01, optimizer state carried over, no warm-up.
- Document masking and RoPE base 1e6 from step 0 of the main phase, so nothing but the context length changes at
  the cooldown. If `fast20` cannot do document masking at 8k, or it costs more than 5% speed, run the main phase
  without it as last time (RoPE base 1e6 still from step 0) and say so in STATE.md.
- The peak rate has never been run on this model. Use the first job of the real run as the stability check: look
  at about 500 steps (loss, routing load max/mean, KDA NaN warnings, block output RMS) before letting the chain
  continue. If it is unstable, restart at 0.7 of the rate and note it.

## 4. Budget: 288 GPU-hours in all, counted per GPU with sacct

| Part | GPU-hours |
|---|---:|
| Merge tests, resume test, anything restarted | 15 |
| Main | 203 |
| Cooldown | 52 |
| SFT | 18 |

These include startup, evaluation and checkpoint time. Keep the running count in STATE.md. If the main phase
runs slower than planned, cut main steps, not the cooldown.

## 5. Run mechanics, the user: "Make it so sampling and eval happens every ~2 hours. And make artifact update every 8 steps. And ckpt happen every 1 hour or so."

- 4-hour chained jobs as before (`--resume --job_minutes 225`, singleton dependency), through `scripts/launch.py`.
- Checkpoint about every hour (about 790 steps) and at every job end. Checkpoints of this model are large: keep
  the newest few and the phase ends, and check the work disk has room before the run. Do not delete any earlier
  run's checkpoints.
- Evaluation and samples about every 2 hours (about 1,570 steps), "same samples as last time": the 8 prompts of
  the last pretraining run.
- Log every 8 steps, and the page updates every 8 steps (about 37 seconds).
- "make new artifact": a new aviz page for this run only (leave `sweeps_ablations_plots` as it is). On it: the
  training loss updating every 8 steps, held-out loss per source, the samples per evaluation point side by side,
  learning rate, tokens per second and MFU, progress and time left, GPU-hours used against the 288, and markers
  where main, cooldown and SFT begin. It must read well on a phone.
- The cooldown follows the main phase automatically in the same chain. **SFT is prepared and tested but not
  started until the user says so.**

## 6. After the main phase is running

- Create `/root/agents/projects/ratmodel/sft/` (yours as well) and move the SFT-specific scripts there
  (data build, launch, page), importing the model from `pretrain/`. Tested, and not before the main phase runs.
- Add a section on this run to your README.
- Olivia's old dev copies (`claude_dev*`, `claude_cooldev`, `claude_sftdev`, `cdx_dev`) and anything else: list
  what can go in STATE.md; no deletion without the user's go-ahead.

Status goes to the user only when they ask me, so keep STATE.md current: what is done, what is running (job ids),
the page link, GPU-hours used, and anything under `FOR MASTER:`.
