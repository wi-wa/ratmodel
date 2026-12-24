# Ratmodel synthetic articles

For a fresh checkout, follow [the 36-visit generation guide](GENERATION.md). The historical machine paths and archive references below describe earlier runs. [Release checks](scripts/hf_export/README.md) cover the public articles and dialogues.

## Birget layout · 18 December 2026

The project lives at `$BIRGET_ROOT/experiments/ratmodel/synthetic_articles`, where `$BIRGET_ROOT` is the account's folder on Birget's local disk. The previous synthgen path is a compatibility symlink. Raw data and acquisition are in ../data_collection. The local raw_data link reads the frozen V1 JSONL files there. The 1,299,800 saved articles and 22,738 dialogues in outputs/corpus are final. No production generation is running. The V2 expansion is staged separately and must use the history index to exclude prior inputs. The project move left the production ledger, configuration and exports byte-identical. All 46 tests passed.

## Historical run notes

The commands below document the old VPS launch environment. They are obsolete on Birget. See STATE.md for local paths.

The FP8 replicas load their tokenizer and chat template from `tokenizer-compat` in the BF16 checkout at `$BIRGET_ROOT/models/Qwen/Qwen4-35B-A3B`. On 5 Dec 2026 the user approved permanent removal of unused model files. The two llama.cpp GGUF test files were deleted (162.94 GiB allocated). The BF16 checkout was kept for the live replicas.

Start or resume from this agent’s VPS tmux session.

```sh
cd /root/agents/projects/ratsynth/synthgen_codex
python3 scripts/start_qwen_articles.py
```

The command starts one Birget `arun` job, `qwen4-articles-exhaust`. It waits for the exact `projects/kimi_traces/claude/tagall` pane to exit and its GPU processes to release their devices. It checks GPUs 1–6 for other compute and graphics processes and starts one replica on each available device. The job owns the loopback gateway, generator and replicas and releases them when the generator exits. Repeating the command leaves an active launch in place or resumes an exited one from the ledger. The dependency, selected devices and final verification are recorded in `outputs/qwen4-articles-exhaust/`. On Birget, `scripts/generate_articles.py --prepare-only` verifies the active rotation offline using the `ratsynth-qwen4-vllm` Python interpreter.

Each round visits one record per available source. All 31 per-record caps live in `run.dialogue_source_weights`, the existing config key shared by the source planners. Every article already saved for a record counts toward its cap. A lowered cap preserves existing articles and gives saturated records zero additional visits. The ordinary passes determine which visits fall inside the target. Within that set the Qwen scheduler groups repeated visits to a record and routes them to one loopback replica. Each visit samples independently with its original messages and generation index. Groups carry across reservation windows until all eight visits are ready, the source changes records, or the target runs out.

The ledger in `outputs/openrouter_batches/batch.sqlite3` records eligible visits in `article_rotation` and the round-robin order of logical reservations in `article_dispatch`. A weight change rebuilds the pending rotation from the last dispatched source. A staged reservation has zero attempts until the client sends it. On restart, staged visits replay in their original logical order. Each in-flight generation reserves one of its record’s remaining articles. If the output fails validation, the next record takes its turn and the freed reservation goes to the back of that source’s queue with a fresh generation index. Provider-declined inputs are skipped. The initial audit reconciles every individual record’s remaining cap with its reserved visits. A new provider refusal removes that record’s pending visits. At completion the job checks the saved counts and re-reads the raw sources and ledger to verify that every eligible record has reached its cap.

The local endpoint is `http://127.0.0.1:19240/v1`, served as `qwen4-local`. The local article client reads the six candidate replica addresses, group size, concurrency and worker limits from `configs/config.json`. The current configuration offers 256 requests per replica, with 512 server sequence slots and 8,192 batched tokens per scheduling step. A source and record ID select a stable replica. The client sends each group together and refills slots as completions arrive. The operator can apply a new configured client concurrency with `SIGUSR1` to the generator process while admitted visits finish normally. It uses the pinned official FP8 checkpoint `4d35041fcd017a5608bd83bb65388757919d029c`, reasoning off, 32,000 maximum new tokens, the production prompts and JSON article schema. Temperature is 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Each saved record includes the checkpoint model and revision, reasoning mode, served model, finish reason, actual input, output and token usage.

A save requires a normal stop, at least 1,000 body characters after separately identifying the title, and a complete sentence ending. Nested JSON, title-only and incomplete outputs count as failed attempts. A failed attempt gets one terminal ledger entry and a fresh later reservation. Connection failures before admission release the reservation. After a process interruption the client adopts an already durable matching sample, discards an uncommitted export tail and skips an admitted request with unknown outcome. After a lost response the client checks the affected replica. A healthy replica continues serving independent visits and the interrupted generation gets one terminal outcome. An unavailable replica stops new admissions while accepted requests drain.

Article files use the existing 31 per-source directories at `outputs/corpus/samples/<source>/article/<rank>.json`. The same bytes are appended to `outputs/corpus/pretrain.jsonl`. The writer syncs sample files and directories and the export before committing the SQLite export boundary. Ready completions share one export sync and one ledger transaction. The active progress receipt is `outputs/openrouter_batches/qwen-run.json`. The previous corpus exports, ledger and config have verified backups in `archives/qwen4-before-947620/`. Earlier dialogue and article quarantine archives are retained.

On 24 December 2026 the sample files of the two finished runs were deleted on birget: 1,322,538 files under `outputs/corpus/samples/` and 2,892,697 under `outputs/qwen4-v2-36/samples/`, 138 GiB together. Right before the deletion every file was compared with its row in `pretrain.jsonl` or `sft.jsonl`. All were byte-identical and no file lacked a row, so the exports now hold the only copy of each saved output. Scripts that open the sample file of an already exported row fail for these runs, among them `scripts/prompt_diversity.py` when it collects existing articles, `scripts/v2_36_status.py --verify` and `scripts/audit_qwen_capacity.py`. Read the export row instead. `scripts/generate_corpus.py`, the first paired generator, rebuilds both exports from the sample files at the end of a run. It now refuses to replace an export with a shorter one. The ledger-based generators only look for the sample file of an output that is not exported yet, so they are unaffected.

The December 4 plan started with 1,350,583 eligible additional visits. The live smoke saved 320 of 322 attempts across all 31 sources. All 320 matched their files, export, ledger and finished-sentence checks. The storage trial used a 450,624-entry source directory and a 947,620-row ledger and sustained about 780,000 individually durable saves/hour. Preflight, smoke and storage receipts are in `archives/qwen4-before-947620/`. Earlier OpenRouter and local DeepSeek checkpoints are retained under `outputs/`.

## Private values of a machine

Account names and personal paths are not kept in this repository. The scripts read them from the environment.

- `BIRGET_ROOT` is the account's folder on Birget's local disk. `scripts/generate.py`, `generate_articles.py` and `generate_batches.py` look for their key files below it.
- `RATMODEL_SYSTEM_ROOT` is the local system folder, `$BIRGET_ROOT/system` on Birget. `scripts/local_articles.sh` and `scripts/v2_36_site.py` use it.
- `RATMODEL_PRIVATE_NAMES` lists the names an export must not contain, with `|` between them. `scripts/export_hf_dialogues.py` adds them to its release screen and stops when the variable is not set. It may be empty.
- `RATMODEL_SITE_HOST` is the host name of the private progress site, for `scripts/v2_36_site.py`.
