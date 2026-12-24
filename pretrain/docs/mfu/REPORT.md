# Olivia MFU at 20 layers

**Update, 23 December.** The follow-up 8k benchmark (TUNE.md in this folder; its HTML version was a private dashboard page) reached 23.148% and 23.127% MFU with 128 rows per step. Use TUNE.md for that implementation. The measurements below describe the earlier three-step experiment and the 32k path.

**Use segmented KDA with four rows per GPU at 8k.** MFU rose from 12.88% to 15.28%, an 18.6% throughput gain. At 32k, segmented KDA alone delivered 13.20% and combining all three changes reached 13.35%, double the baseline throughput. I would use the simpler KDA-only setting at 32k if a one-row micro-batch is preferable. The measured difference between the two was just 1.1%.

For **32 billion tokens at 8k**, the fastest measured configuration projects to **58.8 hours on four GPUs, or 235.2 GPU-hours**, down from 69.7 hours and 278.9 GPU-hours. At 32k the fastest result projects to 67.3 hours and 269.1 GPU-hours. These estimates divide 32B by measured packed tokens/s. They exclude queueing, startup, evaluation, sampling and checkpoint I/O.

## Matched timings

All 14 cases ran in Olivia job **3399603** on the same four GH200s. Every step had 524,288 token positions with MTP enabled. The 20-layer schedule has 40 passes, width 1,280, 256 experts per layer and 10 query heads sharing two KV heads. MFU uses six times `cfg.flop_params()` (666,492,688 at 20 layers) per token divided by the four GPUs' combined dense bf16 peak of 3,957.6 TFLOP/s. It excludes embeddings, attention over the row and MTP FLOPs.

Each row averages the last five of eight benchmark steps, including the final cross-rank consistency check. Figures are short-run estimates. Small differences may vary with power limits and the cost of that check. Peak GB is PyTorch memory allocated during steps, maximum over all four ranks, in decimal GB. Initial model construction separately peaked at 83.2 GB per GPU for 20 layers. The original 16-layer script reports rank 0 peak only.

### 8,192 tokens per row, 64 rows per step

| Setup | Micro | ms/step | tokens/s | MFU | Peak GB/GPU |
|---|---:|---:|---:|---:|---:|
| Baseline, shard 2 | 4 | 4,112.6 | 127,484 | 12.88% | 93.09 |
| 1 · Stream expert gradients | 4 | 4,341.0 | 120,777 | 12.20% | 75.47 |
| 1 · Stream expert gradients | 5 | 4,449.0 | 117,843 | 11.91% | 86.07 |
| 1 · Stream expert gradients | 6 | 4,006.6 | 130,855 | 13.22% | 96.56 |
| 1 + 2 · Stream and replay 14 expert passes | 8 | 3,766.3 | 139,204 | 14.07% | 91.40 |
| 2 · Shard 2, replay all 40 expert passes | 8 | 3,726.9 | 140,678 | 14.21% | 92.66 |
| **3 · Segmented KDA, shard 2** | 4 | **3,467.6** | **151,195** | **15.28%** | 93.26 |
| 1 + 3 · Stream and segmented KDA | 6 | 3,637.8 | 144,123 | 14.56% | 96.69 |
| 1 + 2 + 3 · Stream, replay 14 and new KDA | 8 | 3,601.2 | 145,588 | 14.71% | 91.40 |
| 16 layers, original code | 8 | 2,104.0 | 249,191 | 13.02% | 82.85 |
| 16 layers, updated code, options off | 8 | 2,102.8 | 249,323 | 13.03% | 82.85 |

### 32,768 tokens per row, 16 rows per step

| Setup | Micro | ms/step | tokens/s | MFU | Peak GB/GPU |
|---|---:|---:|---:|---:|---:|
| Baseline, shard 2 | 1 | 7,933.7 | 66,084 | 6.68% | 93.12 |
| 3 · Segmented KDA, shard 2 | 1 | 4,013.1 | 130,643 | 13.20% | 93.35 |
| **1 + 2 + 3 · Stream, replay 14 and segmented KDA** | 2 | **3,967.7** | **132,140** | **13.35%** | 91.64 |

## Decisions

1. **Stream expert gradients with `--shard 3`.** Each GPU now reuses one fp32 buffer pair for the current pass. NCCL reduces the two expert matrices into the layer owner while the GPU continues backward. Before reuse, the owner adds that contribution to its local fp32 slice. The smaller non-expert matrices retain their existing reductions. Static memory fell from 50.7 to 33.1 GB. The extra communication costs 5.6% in step time at micro 4. Micro 5 still needs four backward traversals per GPU (5+5+5+1). Micro 6 needs three (6+6+4) and beats baseline by 2.6% in throughput.
2. **Keep selective recomputation available.** `recompute_qkv=1` replays all KDA input projections. `recompute_moe=14` also replays the first 14 expert gate/up products using their saved routing order. This fits eight rows and beats streaming six by 6.4%. Replaying all 40 with shard 2 also fits. The larger micro-batch pays off before the KDA optimization.
3. **Use the new KDA path at micro 4 for 8k.** The first forward saves exact fp32 boundary states. The second forward, already needed during backward, replays independent segments in parallel. A reverse pass computes the boundary state gradients, then a second grid processes the reverse segments concurrently. The boundary passes still have a serial dependency. This preserves the rounding inside each recurrence. At eight rows the automatic selection uses one segment and the original backward. Once the recurrence is cheaper, the extra replay and communication at eight rows no longer pay for themselves at 8k.

A separate paired kernel test in job 3399713 timed first forward, forward replay and backward together, including the boundary work. At four rows of 8k, the sum of the three median times fell from 10.277 to 4.342 ms per pass with three segments. At one row of 32k it fell from 38.867 to 8.391 ms with 12. The 16-segment 32k case was slower at 9.446 ms. The automatic choice targets at most 128 segment blocks across the chains. Local CUDA 13.0 compilation for sm_90 reports 255 registers per thread and 36,864 bytes of shared memory per block at most for the new kernels. The reverse replay has 4 bytes of spill stores and loads. See `DESIGN.md` for the arithmetic.

## Correctness and limits

- The existing `scripts/check_all.sh` and `scripts/bench20/check20.sh` cases passed. I inspected the output of individual tests because both shell scripts continue on failure. This includes KDA, depth mix, recomputation, document resets, optimizer, SwiGLU and the full width-1,280 comparison. Releasing old comparison tensors in `scripts/check.py` let the previously memory-limited width test finish at 58.34 GB with unchanged assertions.
- `scripts/check_kda.py segments` passed against autograd. `scripts/bench20/check_segments.py` found exact equality to the old recurrence for outputs, writes, every defined checkpoint and all six backward results. Cases included zero write strengths, extreme decays, uneven tails, document resets and the benchmark lengths.
- An additional strict distributed gradient test failed with FlashAttention-4. In the diagnostic rerun the largest relative error was 0.00282. Repeating the unchanged baseline also differed by up to 0.00251 before the attention layer. With the same math SDPA backward on both sides, baseline repeats were identical and the maximum relative error in the expert gradients on the owner GPU was 8.60e-8 across streaming, streaming plus replay, and all changes together. The speed runs used FlashAttention-4.
- Across the eight full-model steps, maximum absolute loss differences from the corresponding baseline were 2.01e-5 or less for the main loss and 1.63e-5 or less for logged MTP loss. Both are below 1e-4. There were no GPU resyncs. The new benchmark checked all ranks' weights and optimizer state for nonfinite values. The 16-layer control differed by 0.05% in time.
- These were benchmarks only. I did not run long training, build a corpus, or test checkpoint resume with the new options. I left the original project untouched. The speed comparison fixes global batch size and does not extrapolate a 128-row result.

## Adoption

Copy these nine files from `cdx_pretrain_and_sft/segmented/` into the same relative locations in `pretrain_and_sft/`. `src/cuda/segments.cu` is new. `ADOPT.txt` contains this list and `adopt.patch` contains just these changes against the source snapshot. The code root now contains the follow-up experiment. Use the archived copies here for the original three steps, or use the complete set in full.files for fast20.

```text
src/config.py
src/fast_model.py
src/parallel.py
src/optim.py
src/cuda_ext.py
src/cuda/kda.cu
src/cuda/segments.cu
scripts/train.py
scripts/launch.py
```

The ninth file is only needed for the normal launcher. It forwards `shard=` and sets the allocator used in these Olivia tests for shard 2 and 3. I tested command construction offline with submission and sync intercepted. The actual jobs ran the trainer through the existing Slurm container wrapper.

All new model options default off. These launcher arguments select the fastest measured settings and the matching dataset for each context length. Keep the optimizer and schedule from the intended training recipe.

**8k, fastest observed**

```text
on=olivia gpus=4 data=mix_v3_t8192 n_layer=20 kv_ratio=5 ctx=8192 batch_seqs=64 mtp=1 micro_seqs=4 shard=2 kda_segments=-1
```

**32k, fastest observed**

```text
on=olivia gpus=4 data=cool_v1_t32768 n_layer=20 kv_ratio=5 ctx=32768 batch_seqs=16 mtp=1 micro_seqs=2 shard=3 recompute_qkv=1 recompute_moe=14 kda_segments=-1 doc_mask=1 rope_base=1000000
```

Direct `scripts/train.py` takes `--shard 2` or `--shard 3` after the key/value overrides. For direct calls the tested environment was `PYTORCH_ALLOC_CONF=expandable_segments:True` inside the container. The exact benchmark commands are in `scripts/bench20/study.sh`.

Optional test files are `scripts/check.py`, `scripts/check_kda.py` and `scripts/bench20/{check_launch.py,check_segments.py,check_stream.py,compare.py,study.sh}`. The original checks and configurations otherwise stay as they are.

## Accounting and evidence

**2.0833 of 6 GPU-hours used.** Slurm accounting gives 7,500 GPU-seconds, including the failed test. No jobs remain.

| Job | Purpose | GPUs | Elapsed s | GPU-s |
|---|---|---:|---:|---:|
| 3399606 | Initial gradient comparison, failed | 2 | 34 | 68 |
| 3399705 | Repeat and controlled gradient comparisons | 2 | 79 | 158 |
| 3399723 | Standard checks | 1 | 211 | 211 |
| 3399713 | Kernel timings, exactness and 20-layer checks | 1 | 97 | 97 |
| 3399792 | Segmented autograd and combined gradients | 2 | 35 | 70 |
| 3399603 | All model timings | 4 | 1,724 | 6,896 |
| 3399615 | Redundant job cancelled before allocation | 0 | 0 | 0 |

Raw logs are in `logs/slurm-*.out`, step records and JSON in `results/stream/`, and the derived metrics in `results/summary.json`. Run `python3 scripts/bench20/compare.py results/stream` locally to check loss tolerances and read the table. The benchmark script used `study.sh stream 8 base:2:4:64 s4:3:4:64 s5:3:5:64 s6:3:6:64`, with the remaining controls appended in that script. Its 16-layer stock control used a private unmodified code copy under `cdx_dev/stock`.
