# Where the data lives

Each dataset has one home. Other copies are either build inputs that can be deleted once the home copy is verified,
or listed here as a known duplicate. Token counts use the project's 32,768-entry tokenizer (Mix v3).

State on 24 December 2026.

Paths: `$PROJECT` and `$WORK` are this project's folders in Olivia's project area (backed up) and work area (not
backed up); `$BIRGET_ROOT` is the project's folder on birget.

## Text datasets: Hugging Face `Ambulare/ratmodel` (public)

296 JSONL files, 75.8 GB, under `data/` (dataset head `7ca49cf7`). This is the source of truth for all training text.
The 289 files of the first six rows are the data of the December run; the seventh row is optional and unused.
The dataset card (README.md at the Hub root) defines one named configuration per folder; loading the repository by
its bare name reads `articles` only, and `articles_unaudited` only when named.

| Folder | Content | Documents | Tokens |
|---|---|---:|---:|
| `data/articles/` | Synthetic articles (1,299,800 original + 2,892,697 high-yield) | 4,192,497 | 7,087,495,979 |
| `data/raw_data/` | Raw rationalist sources: posts with comments | 238,075 | 818,775,663 |
| `data/pretrain_code_and_math/` | FineMath 4+, Proof Pile, Stack-Edu | 2,850,598 | 4,000,000,000 |
| `data/traces/kimi_k2_7/` | Sanitised Kimi reasoning traces | 806,964 | 1,460,241,001 (training format) |
| `data/traces/` (six other sets) | Cleaned agentic traces | 117,320 | 1,833,789,305 (training format) |
| `data/dialogues/` | Generated dialogues (not used in SFT) | 22,738 | 27,107,954 |
| `data/articles_unaudited/` | Optional articles of the reviewed pipeline (`qwen4-2x-continue`): model-reviewed, independent audit pending, **not in any training corpus**; own schema (23 fields) | 73,172 | 125,351,812 |

- 2,885 raw documents are held out (`metadata.held_out = true`, 14,068,781 tokens). 27,404 articles were generated
  from them and are **not** removed from `data/articles/`: every corpus build must drop articles whose `source_id`
  points at a held-out raw document.
- The article field `rank` is a generation counter, not a quality score. Raw documents carry `metadata.priority`
  (high / standard / other); 1,668,669 articles come from high-priority sources after the held-out filter.
- 447 of the dialogues (538,235 tokens) also come from held-out raw documents and need the same filter.
- The trace rows above count the cleaned pools. The published shards hold the rows that a training stage of the
  first run used: 801,576 Kimi conversations and 117,182 agentic rows (3,679 of them own web-agent episodes, source
  `qwen_agentic`); 898 rows have credential-like values masked.
- `data/traces/qwen_agentic/` (the own web-agent episodes): 932 of its 3,679 rows contain the public address of the
  rented machine that ran the episodes, where a web page echoed the visitor's address. Found on 24 Dec 2026, after
  publication and after both full runs had these rows in their corpora. The user's decision: the machine is terminated,
  the files are left as they are. For that reason the two agentic held-out sets are not published (below).
- `heldout_tokenized/` (6.2 MB, since `7ca49cf7`): the six tokenised held-out sets the December build copies from the
  first run (articles = `val_tokens.bin`, kimi, web, lesswrong, scott, traces; 12 files, README, SHA256SUMS).
  `pretrain/scripts/run23/build.py` reads them from there and the tokenizer from `pretrain/tokenizer/tokenizer.json`.
  Not published: `val_agentic_*` and `val_agentic_asst_*`; they are in every tokenised corpus on Olivia
  (`build.py --agentic_heldout`).
- `data/rl/lwbench.jsonl` (16.5 MB, configuration `rl_lwbench`): the benchmark the RL environment and the evaluation
  read. The two MATH files of the RL setup are third-party problems and are rebuilt by
  `evals_and_rl/rl_and_evals/scripts/get_math.py`.
- `data/articles_unaudited/`: of 75,014 model-reviewed candidates, 1,842 were screened out (1,663 mention their
  editorial brief, 176 overlap held-out text, 2 credential-like patterns, 1 phone-like number). 67 rows have two
  parents (`sources`). The 3,600 unreviewed drafts of the run were not published. Marker text and screen rules are in
  the dataset card (README.md at the Hub root).
- `generation/qwen4-v2-36/` (11 MB): the frozen source selection of the high-yield run and SHA-256 digests of 13-word
  windows of held-out text; with `article_synthgen/scripts/restore_generation.py` they rebuild that run's inputs
  byte for byte (`article_synthgen/GENERATION.md`).
- Built by `article_synthgen/scripts/export_hf_ratmodel.py` (articles, raw data),
  `article_synthgen/scripts/export_hf_dialogues.py` (dialogues),
  `traces_collect_and_filter/scripts/hf_export/` (traces) and `datacollection/code_and_math/` (code and mathematics).

## Models: Hugging Face `Ambulare/ratmodel`, `models/`

`models/v0/` is the first full run (uploaded 24 Dec 2026; dataset head `398106d6`), with a README, `tokenizer.json`
and a `config.json` per checkpoint:

- `cooldown/step_23520.pt`: end of the main phase, right before the cooldown (sha256 `98b84be1…a305f9`). Only copy.
- `base/step_31308.pt`: after pretraining and cooldown (sha256 `6aecd7ef…178ef4`). Only copy.
- `sft/step_33208.pt`: after SFT (sha256 `981b76f9…ef3d8c7`). Also on Olivia.
- `post_rl/`: two RL adapters on top of `sft` (`r3_mix4` step 115, `r3_mix4_2pass` step 81), their training logs,
  `metrics.json` (per-step training metrics and the held-out evaluations) and a README. Built by
  `evals_and_rl/rl_and_evals/scripts/stage_post_rl.py`.

## Tokenised corpora and checkpoints: Olivia

- Corpora: `$PROJECT/pretrain/data/`: the December run's `r23_main_t8192`, `r23_cool_t32768` and `r23_sft_t32768`
  (their `stats.json` and `SHA256SUMS` are in `pretrain/results/corpora/`; built by `pretrain/scripts/run23/build.py`
  from the Hugging Face data at commits `499ff64e14ef` (main, SFT) and `80cd6a8a41c1` (cooldown)), and the first
  run's `mix_v3_t8192` 4.111B tokens, `cool_v1_t32768` 4.075B, `sft_v1_t32768` 0.996B, and older ones.
- Checkpoints: `$WORK/pretrain-claude/ckpt/` (work area, not backed up).
  Of the first full run (v0) only `m1209_073133/step_33208.pt` is kept (final SFT model, the start point for RL);
  the other two published checkpoints are on Hugging Face only. The December run writes to `m1223_204517/`.

## Generation and filtering work: birget (nothing left)

birget holds no ratmodel code, data, logs or checkpoints since 24 Dec 2026 (it held 694 GiB on
23 Dec). The project folder (`$BIRGET_ROOT/`), the staging folder and the local run-log folders no longer exist.
What the last round removed (13.6 GiB, 15,923 files, on the user's go):

- the raw corpus build `data_collection/corpus_v2` (its `sources/` were identical, record for record, to
  `data/raw_data` on Hugging Face; the build inputs, indexes and `history.sqlite` had no other copy);
- the first version of the raw corpus (fully on Hugging Face: all 53,359 records read back exactly through the
  version-1 overrides stored with the published records);
- the source of the source-explorer site and the site publisher's input files (the user's decision: the published
  site stays up as it is and is not rebuilt);
- tokenizers, held-out sets and statistics of the earlier corpora (the tokenizer is `pretrain/tokenizer/tokenizer.json`;
  the six public held-out sets are on Hugging Face under `heldout_tokenized/`; Olivia has all of them);
- the RL pilot, smoke and bench runs made on birget (their logs are in `evals_and_rl/rl_and_evals/run_logs/birget/`);
- the job logs of birget's development runs (in `pretrain/run_logs/birget_dev/job_logs/`), the working clones (nothing
  unpushed) and the cleanup records.

Still on birget, not part of ratmodel's data: the user's API key files and logins (kept on their decision), one small
Python environment that was probably this project's data-build environment (126 MiB; the user decides), and other
projects' folders (one of them holds the originals of the web-agent tasks and prompts that are in
`traces_collect_and_filter/web_agent/`).

Earlier rounds, for the record:

Deleted on birget on 23 and 24 Dec 2026, on the user's instructions: the obsolete raw-corpus builds; the per-article
sample files (140 GiB, byte-identical to rows of the exports); the Hugging Face export data folders (70 GiB, verified
against the Hub; receipts kept); `data_collection/downloads` (the download cache; a new crawl would not return the
same content); the tokenised training files (30 GiB; Olivia has byte-identical copies of `mix_v3_t8192`,
`cool_v1_t32768` and `sft_v1_t32768`, and `mix3_build.py` etc. can rebuild them, though not bit-identically);
the rebuildable trace intermediates and the `K2-Horizon-3.7B` weights (public model `IFM/K2-Horizon-3.7B`); and all
checkpoints: `m1130_005049` and SFT v5 (`sft5_lw`) had no other copy and are gone, `step_31308.pt` and `step_33208.pt`
went after their upload to `models/v0` was read back in full.

Second round on 24 Dec 2026 (176 GiB), after checks from two sides:

- The generator's three exports (`corpus/pretrain.jsonl`, `corpus/sft.jsonl`, `qwen4-v2-36/pretrain.jsonl`). Before the
  deletion all 4,215,235 rows were compared with their Hugging Face rows by id (text or messages, source, record id,
  comment ids, span, generation index, rank, model): no difference. The prompts they stored can be rebuilt from the
  Hub and main: `article_synthgen/scripts/verify_hf_prompts.py` reproduces both messages of every article and dialogue
  and checks three checksums. Gone for good: the raw model output before clean-up, provider message ids, per-row usage.
- The generation ledgers (`openrouter_batches`, the `qwen4-v2-36` ledger, `local_articles`). Their summary is in
  `article_synthgen/generation_records/` (counts per run, source, model and provider, usage totals, final rotation
  state, the 22 refused and 4 blocked source records, sha256 of the exports). An exact resume of those runs is no
  longer possible.
- `sft_mix1` and `sft_mix2` (pools for an SFT data builder of 2 and 3 Dec; not an input of any full run; the raw
  documents and dialogues are on Hugging Face, the threads can be rebuilt with `build_sft_mix1_pools.py` and
  `build_sft_mix2_pools.py`), the three pre-run archives, and finished runs' lock, log and check files.
- The old code copies: `train/claude*`, `cool`, `mix3`, the trace scripts, the RL code, the benchmark env files
  (1,372 files; 273 were older versions that main does not have). `train/claude/logs` went after all 264 files were
  found byte-identical to files restored from `pretrain/run_logs/`.

Third round on 24 Dec 2026 (33 GiB): `qwen4-2x-continue` after its 73,172 screened articles were read back from
Hugging Face (gone: the 3,600 unreviewed drafts and the per-shard ledgers with the rejection record; the 1,842
screened-out reviewed articles are set aside privately on birget), the high-yield run's inputs (rebuilt byte for byte
from Hugging Face and main first), and the pilot, yield-audit and model-test folders (their numeric summaries are in
`article_synthgen/tuning/`).

Fourth round on 24 Dec 2026 (223 GiB allocated), on the user's instructions: `traces/` (38 GiB; before the deletion every
published trace row was matched to a row of the cleaned sets; gone for good: the near-raw agentic mix, the stage tables,
the 5,388 Kimi and 138 agentic cleaned rows that no training stage used, and birget's copy of the 4,096 raw web-agent
episodes), `lesswrongbench/` (the generation data of the benchmark's 16k run), `pretrain_claude_backup` (every log and
result in it is on main; the notes in it are on the VPS), both Qwen 4 weight checkouts (162 GiB, public models), four
Python environments, the 1,842 screened-out reviewed articles and the provider batch records.

Deleted on Olivia on 24 Dec 2026: the 19 other checkpoints of the first full run (no copy exists, except
`step_31308.pt` on Hugging Face), and all dev copies of code (pretrain dev folders, the Codex MFU folder, RL code
copies, the article-experiment code).

Deleted on Olivia and the VPS on 24 Dec 2026 (evening), on the user's instructions:

- Olivia: the container download cache (27 GB; the container image itself stays, its recipe is
  `pretrain/tools/containers/pull.sh`); the early article experiments (`ratsynth` folders in the project and work
  areas, 7.8 GB: inputs, two small article-training runs, environments); the 101 RL adapters other than the two on
  Hugging Face, and all RL rollout files (1.3 GB together). Everything else stays on Olivia: the frozen code of the
  December run, the container and tools, the December corpora, the first run's corpora, `mix_v2_tok32k`, the Hugging
  Face download and build work of the December build, the checkpoints, the kernel cache, the RL data.
- VPS: the activations the Kimi probe was trained on (`emb12/`, 3.8 GB; recomputed with
  `traces_collect_and_filter/scripts/extract_l12.py`, see `traces_collect_and_filter/probe/README.md`); the labeling
  server was stopped. The raw Kimi set (`kimi_pb/`, 14 GB), a download of the public Hugging Face dataset
  `cm00cm/kimi-k2.7-open-perfectblend-regenerated` (commit `61c25e3e7255`; the four shards hashed equal to it before
  the deletion). The RL rollout files (370 MB; the per-step metrics of every RL and eval run are in
  `evals_and_rl/rl_and_evals/run_logs/`). The old repository history from before the restructure of 23 Dec and the
  archive of Olivia's article-experiment code.

## Logs, results and pages: VPS

`pretrain/results/` and `pretrain/logs/` (the originals; they stay on the VPS, the user's decision of 24 Dec), and the
published pages. The tuning page's inputs that were not in git (`pretrain/page/rows.json`, `rows.log.jsonl`, the run
list with the December run) are tracked since 24 Dec. All run logs are also in git,
compressed, under `pretrain/run_logs/` (index in `RUNS.md`; `scripts/pack_logs.py unpack` restores them byte for byte).
