# Run the frozen 36-visit Qwen writer

Use this directory as the working directory. This recipe regenerates the selection, prompts, sampler and serving settings. Sampling, asynchronous scheduling and hardware can change the generated text. To reproduce historical training data, read the published articles. The optional `qwen4-2x-continue` set is excluded by default.

## Environment

The measured setup used Linux x86-64, CPython 3.12.11, A100 80 GB (SM80), CUDA 13.0, GCC 13, NVML and nvidia-smi. The observed driver was 620.70.10. Use local storage for code, weights, caches, scratch space and output. Plan for a large in-memory source index, the model weights, nearly 84 GB of export JSONL, a second copy in individual samples, the ledger and more than three million free inodes.

```bash
bash engines/setup-vllm.sh "$PWD/../qwen-venv"
source ../qwen-venv/bin/activate
export RATMODEL_MODEL_ROOT="$PWD/../models"
export CUDA_HOME=/usr/local/cuda-13.0
export CC=gcc-13 CXX=g++-13
```

The setup uses uv and the full 201-package snapshot in `engines/requirements.lock`. The vLLM wheel URL includes its commit. Use absolute compiler paths for a custom GCC installation and include its library directory in LD_LIBRARY_PATH as needed. Set RATMODEL_ENGINE_CACHE to relocate engine caches.

## Restore the public data

```bash
python scripts/restore_generation.py --write
python -m unittest discover -s tests
```

The default without `--write` checks the complete restore in memory. Public reads use no token. The base HF commit is pinned in `scripts/hf_read.py`. Two files under `generation/qwen4-v2-36/` are pinned by checksum in `generation_records/high_yield/assets.json`. Use `--assets-revision COMMIT` to select an HF revision with those files. For a local copy, `--hf DIR` expects the dataset root with data/, models/ and generation/. Set `--assets DIR` when generation/ has a separate parent directory.

| Restored file under outputs/ | How it is produced |
|---|---|
| v1-method-estimate/counts.jsonl | Decompress the exact frozen public selector output and verify its checksum. The original selector is preserved as scripts/scan.py. Recomputing that historical scan also requires the legacy V2 release and history database. |
| qwen4-2x-20261219/excluded.json | Copy the 688 frozen exclusions in Git. |
| qwen4-v2-36/inputs/*.jsonl | Apply the original eligible-record selector to the canonical raw records, then use the frozen selection. Verify all 81 SHA-256 values. |
| qwen4-v2-36/index.json and manifest.json | Rebuild the ordered byte offsets and verify against the original manifest in Git. Install that manifest last. |
| qwen4-v2-36/original.sqlite | Rebuild the exact digest lookup from original articles. Verify the sorted digest root. The older evidence pilot's lead-search index and offsets have a different purpose. |
| mix_v3_tok32k/tokenizer.json | Verify and copy models/v0/tokenizer.json from the base release. |
| mix_v3_tok32k/heldout-13grams.sha256.bin | Verify 231,896 sorted SHA-256 digests of the ASCII 13-word windows from Mix v3 LessWrong and Scott validation. This reproduces the generator exclusion test without distributing the decoded texts. |

The optional continuation screen also uses 561 exact article hashes in Git. Kimi, web and trace validation files have no role in this writer. An original validation directory can be selected using RATMODEL_VALIDATION. Run restoration before the test suite so the tokenizer is available. Use a fresh output directory for a new experiment. Once the ledger exists, resume by restarting the servers and client with the same output directory.

## Model and tokenizer

Only tokenizer-compat from the unquantized revision is required. Download the two pinned snapshots with the HF CLI in the generator environment.

```bash
fp8=4d35041fcd017a5608bd83bb65388757919d029c
bf16=849378c8db0d4537b7c6731738147378729d8920
hf download Qwen/Qwen4-35B-A3B-FP8 --revision "$fp8" --local-dir "$RATMODEL_MODEL_ROOT/Qwen/Qwen4-35B-A3B-FP8/$fp8"
hf download Qwen/Qwen4-35B-A3B --revision "$bf16" --include 'tokenizer-compat/*' --local-dir "$RATMODEL_MODEL_ROOT/Qwen/Qwen4-35B-A3B/$bf16"
python engines/engine_probe.py
```

The probe checks installed package pins, the model index, weight shard presence and the five compatibility files including chat_template.jinja. The launcher uses Humming, FP8 weights and KV cache, BF16 recurrent state, host PLE, 65,536 context length, 512 streams and 8,192 prefill tokens per engine. Thinking is off.

## Serve and generate

The six-replica run uses physical GPU indices 2 through 7 and loopback ports 19442 through 19447. Obtain this allocation first. Capture the UUIDs once and use the same variable in all seven processes. Each worker verifies identity, running processes and at most 128 MiB occupied immediately before launch.

```bash
RATMODEL_GPU_UUIDS="$(python engines/bench.py 2 3 4 5 6 7)"
export RATMODEL_GPU_UUIDS
for gpu in 2 3 4 5 6 7; do
  python -u scripts/v2_36_server.py "$gpu" >"outputs/qwen4-v2-36/server-$gpu.log" 2>&1 &
done
```

Wait for all six supervisors to report Ready. The client checks each worker's PID, heartbeat, model revision and endpoint before scheduling.

```bash
python -u scripts/v2_36.py >>outputs/qwen4-v2-36/client.log 2>&1
```

In a separate shell use `python scripts/v2_36_status.py --verify 256` to validate recent output. The final receipt stops the supervisors. The target is 4,724,997,234 saved article-text tokens with up to 36 visits per parent, grouped by eight. The aggregate tuning results are in [tuning/serving](tuning/serving/README.md).

The alternate `scripts/start_qwen_articles.py` wrapper is for the earlier remote arun workflow. Set RATMODEL_REMOTE_ARTICLES and RATMODEL_REMOTE_PYTHON for the remote checkout and executable. The remote environment needs its own model root and allocation. The local Bubblewrap wrapper expects a local /data checkout, RATMODEL_SYSTEM_ROOT, local home and tmp directories, and optionally RATMODEL_VENV. The high-yield commands above can run directly in an already isolated environment. No article generation API key is needed.
