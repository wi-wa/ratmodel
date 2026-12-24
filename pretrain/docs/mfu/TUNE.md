# Tuning 20-layer pretraining on Olivia

**23.148% and 23.127% MFU** in two independent four-GPU comparisons on Olivia. The tuned model processed **228,876–229,082 packed positions/s** at 128 rows per optimizer step. Throughput improved by 45.8–46.1% over the 128-row segmented model on the same GPUs. Weighted validation loss changed by −0.000022 and +0.000058 nats per token. The earlier three-step experiment and its patch are in the original report (REPORT.md in this folder; its HTML version was a private dashboard page).

The target is **23% MFU**, or **227,621 packed positions/s**. At 128 rows per optimizer step that permits **4,606.7 ms** for all forward passes, backward passes, collectives and updates. I used the trainer’s active-parameter convention throughout. It credits six times 666,492,688 FLOPs per position and divides by the combined 3,957.6 TFLOP/s bf16 peak of four GH200s. The definition excludes embeddings, attention over the sequence and MTP from the credited FLOPs. Their time is included.

I kept the architecture, 8,192-token context, expert routing, MTP objective and precision policy fixed. R14 and R20 are revisions of the same 20-layer implementation. Both run layers 5–14 three times, for 40 layer passes with 31 KDA and nine grouped-query attention calls. Each layer has 256 experts of width 320 and selects eight per token, including the pinned expert. Each speedup compares models on the same four GPUs in one Slurm allocation. I started at 64 rows per step, then used the authorized 128 rows for both sides of the matched tests. Each GPU processes four rows per micro-batch. These short benchmarks use the 29,400-step schedule from the previous tests with the same optimizer settings on both sides. They do not establish quality equivalence between batch sizes.

## Matched results

All times are arithmetic means after three warmup steps. Each row includes input preparation, communication, optimizer work, and the cross-rank check on the last step. Validation runs also collect gate and depth statistics during training. The clock excludes startup, writing logs, held-out evaluation and checkpointing. The throughput is total packed positions divided by total elapsed step time. GB denotes the highest CUDA allocation reported by any of the four ranks, in decimal gigabytes.

| Job | Implementation | Timed steps | Rows | ms/step | Positions/s | MFU | GB/GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| 3403702 | Segmented | 9 | 64 | 3,441.9 | 152,325 | 15.392% | 93.26 |
| 3403702 | Segmented | 17 | 128 | 6,685.6 | 156,840 | 15.848% | 93.41 |
| 3403702 | R20 | 17 | 128 | 4,577.3 | 229,082 | **23.148%** | 98.44 |
| 3403741 | Segmented | 17 | 128 | 6,678.6 | 157,005 | 15.865% | 93.41 |
| 3403741 | R20 | 17 | 128 | 4,581.4 | 228,876 | **23.127%** | 98.44 |
| 3403741 | R20 profiled | 17 | 128 | 4,587.0 | 228,597 | 23.099% | 98.44 |
| 3403615 | Segmented | 21 | 128 | 6,724.7 | 155,929 | 15.756% | 93.41 |
| 3403615 | R14 | 21 | 128 | 4,588.0 | 228,548 | **23.094%** | 98.44 |
| 3403632 | Segmented | 17 | 128 | 6,728.1 | 155,851 | 15.748% | 93.41 |
| 3403632 | R14 with validation | 17 | 128 | 4,593.6 | 228,269 | **23.065%** | 98.44 |

**R20 is the implementation in the code root.** I ran R20 first in 3403702 to reverse the earlier order. Its median was 4,572.6 ms. Sixteen of 17 timed steps cleared 23%. The mean beats the target by 29.4 ms, including a final 4,606.2 ms step with the replica check. Counting only scored tokens gives 229,035 tokens/s and 23.143% MFU. In job 3403741 the segmented reference ran first. The same R20 source reached 23.127% over 17 timed steps, again with 16 over target. The median was 4,576.9 ms. Scored throughput was 228,829 tokens/s and 23.122% MFU. Slurm assigned both matched R20 jobs to gpu-1-53. They reported mean SM clocks near 1,458 and 1,456 MHz. The margins over the target are small relative to node-to-node clock variation.

**Independent check on a different node.** Job 3403760 ran the packaged R20 model on gpu-1-17 at the same 128-row batch. The nine steps after warmup averaged **23.339% MFU**, 4,539.7 ms and 230,979 packed positions/s, with 98.44 GB peak per GPU. This job checked the absolute threshold only. All quoted speedups use pairs from the same allocation.

Doubling the global batch alone improved throughput by 3.0% on that node. The combined speedup over the 64-row reference was 50.4%. With equal 128-row batches the original code spent 6,551.3 ms in forward and backward, 6.3 ms finishing reductions and collecting diagnostics, and 128.0 ms in the optimizer and gather. R20 spent 4,493.8, 6.5 and 77.0 ms respectively. Peak allocation rose by 5.03 GB per GPU. **98.44 GB is 91.68 GiB**. This excludes CUDA context overhead and allocator reservations. The mixed validation batch sizes fit, but there is little room on the tested 95 GiB devices for additional resident tensors.

R14 cleared 23% on every timed step of 3403615. Its step times ranged from 4,575.9 to 4,600.8 ms. The median was 4,587.1 ms and the sample standard deviation was 6.7 ms. The final step including the replica check took 4,598.1 ms. Counting only scored tokens gives 228,500 tokens/s and 23.089% MFU. Over all 24 steps, the maximum absolute loss differences were 0.0000754 main and 0.0000822 MTP. R14 had one idle expert on steps 22 and 24, compared with zero on the reference. No benchmark needed replica correction. The end-of-run checks also verified finite weights and optimizer states on all four ranks.

### Projection for 32 billion tokens

At the measured speeds in job 3403702, the 64-row segmented model would take 58.35 hours on four GPUs and the 128-row segmented model 56.67 hours. At R20's rate, the projection for **32B packed positions is 38.80 wall hours or 155.21 GPU-hours**. For 32B scored targets it is 38.81 wall hours or 155.24 GPU-hours. Job 3403741 independently projects to 38.84 hours or 155.35 GPU-hours for 32B packed positions. These are throughput projections. Allow extra time for queueing, initialization, evaluation, sampling and checkpoint I/O. Production routing, GPU clocks and utilization can change over a long run.

## What the profile showed

Job 3401101 captured asynchronous CUDA events on every GPU on the fourth and fifth steps. The baseline includes segmented KDA, sharded expert weights and momentum, and a four-row micro-batch. The trainer reported 3,483.6 ms per step, 150,502 positions/s, 15.21% MFU and 93.26 GB peak at 64 rows over seven timed steps. The mean from the start of the first micro-batch to the end of the gather was 3,441.5 ms at 64 rows. The last micro-batch took 887.0 ms compared with 806.9 ms on average over the first three. That difference includes competition with asynchronous gradient reductions. A separate single-GPU CUPTI trace in 3401103 located 44.0 ms of gaps across 7,493 launches per micro-batch.

The table reports GPU event time in milliseconds per four-row micro-batch. Each column averages over all four ranks and includes the final backward with communication. Events assign a wait to the stage where the main stream waits. Some matrix products, replay work and communication run on other streams. The columns measure elapsed intervals and overlap affects the attribution of each interval. The share of step overhead fell in part because the later profiles spread each optimizer update over eight micro-batches per GPU instead of four. The optimizer's combined attention and router update counts as step overhead. The fused derivative in R20 groups the activation-gradient product with the expert pointwise operations. Use the same-job step comparisons for speedups.

| Work | Initial, 64 rows | First combined candidate, 128 rows | R20, 128 rows |
|---|---:|---:| ---: |
| Expert matrix products | 203.84 | 182.64 | 91.09 |
| KDA recurrence and state gradients | 152.57 | 68.41 | 59.47 |
| Depth mixing | 111.99 | 68.29 | 83.12 |
| KDA projections | 95.55 | 90.56 | 74.79 |
| KDA convolution, decay and output gates | 69.44 | 55.76 | 44.32 |
| Token losses, heads and embedding | 64.87 | 47.68 | 40.69 |
| Grouped-query attention | 63.91 | 71.67 | 68.81 |
| Routing | 31.98 | 16.67 | 45.85 |
| Expert pointwise operations | 31.92 | 32.26 | 50.07 |
| Step overhead | 34.29 | 18.21 | 14.64 |
| **Total** | **860.37** | **652.17** | **572.85** |

I averaged eight GPU traces from 3403741, two per rank. The mean was 4,582.8 ms from first forward to completed gather. An earlier micro-batch averaged 552.1 ms. The final one, concurrent with reductions, averaged 600.8 ms. The remaining interval through gather was 117.1 ms. Depth-mix backward took the largest single labeled interval, 514.9 ms per step. Expert weight products ran on a second stream. The time charged to their launch sites fell as some of their cost moved into later waits, including those around routing and depth mixing. The reported times in each column still sum to the measured interval before rounding.

In job 3401756 both models used 128 rows. With instrumentation on two of seven timed steps and the final cross-rank check included, the baseline averaged 6,778.4 ms and the first combined candidate averaged 5,267.9 ms. MFU rose from 15.63% to 20.11%. Both models encountered the node power limit. Measured SM clocks averaged 1,692 and 1,440 MHz respectively. The main loss differed by at most 9.54e-7 and the MTP loss by 1.25e-5 over ten steps. These measurements guided further tuning. The first combined candidate used a larger MTP slice and a different ordering of several backward reductions. I tested changes to recover the original reductions in subsequent versions.

Job 3402582 included the first version which combined three expert visits, and kept all 14 steps of each loss curve. The steady mean over steps 4–14 improved from 6,695.2 to 5,089.6 ms (15.83% to 20.82% MFU). The median was 4,805.4 ms for the candidate. Its final optimizer interval, including the replica check, took 3,223 ms. The timestamp of the compiled checksum library was one second before the result file. That earlier build compiled it lazily on the last step. The reported means include the full cost. The largest main and MTP loss differences were 8.59e-6 or less.

In 3403159 the residual epilogue, faster depth updates and combined expert products reached 22.58% over 11 timed steps. The following R9 test in 3403257 added a full validation pass. The optimized path averaged 4,664.8 ms over 17 timed steps, with 98.43 GB peak allocation. Main and MTP loss differences stayed within 6.97e-5 and 2.68e-5 respectively over all 20 steps. On 3,071,879 held-out positions, the weighted loss changed from 8.834368 to 8.834333 nats/token. The six individual differences were at most 6.82e-5. The native runs followed slightly different routing trajectories. On one step the worst expert load divided by mean load differed by 0.705 between the two runs. Neither logged an idle expert.

## How the four-row path works

Only `fast20=1` selects the new model. It inherits the layer schedule, packed-data loader, causal FA4 calls, target construction, MTP objective, optimizer settings and checkpoint layout. The ordinary 16-layer and 32k paths never load these kernels.

* **KDA.** Save a full-precision forward state halfway through each row so backward can replay the row in two pieces. Save two state derivatives during the reverse scan so the remaining backward work can run in three pieces. Four consumer warps share each 16-token tile as a loader brings in the next tile. The kernel uses Hopper warp-group matrix instructions for the state read and reverse update. The exact split into key columns becomes possible after computing the gradient of V. Restoring the forward states runs alongside the reverse scan. The V convolution can start before the Q and K derivatives finish. The expert backward starts recomputing the KDA inputs for the same layer while it finishes its router gradient. The convolution derivative loads two key-gradient rows ahead. In R20 the forward filter also prefetches two rows of inputs, and backward replay prefetches four. Only replay stores the two inverse norms.
* **Experts.** Keep the original router score, ranking, tie order, pinned expert and normalization. A stable bitset layout replaces the sort. One group of warps gathers activations and requests weight tiles while two other groups alternate the gate/up products. The backward reuses that tile list and the saved activation's storage. Three visits to a looped layer contribute to a single fp32 accumulation per routed weight tile. Larger experts run first to reduce the wait for the last tile. The always-on expert uses its dense fp32 product. A stream fence protects the last reader of a residual gradient.
* **Depth mixing.** Reuse the inverse RMS of a completed block, which stays fixed for all later queries. Differentiate the current residual immediately. Apply the other updates in one pass at the block boundary, in their original order with each intermediate bf16 rounding. A barrier includes all 160 readers before the loader can reuse shared memory.
* **Heads.** Use the trainer's per-position cross-entropy reduction trees, keeping the gradient in the logits buffer. Batch the MTP matrix products and embedding gradients with each 4,096-position group still distinct. Apply the original ordered bf16 additions. The main and MTP loss weights are unchanged. R20 adds each bf16 weight derivative to the fp32 buffer using fp32 arithmetic without allocating a separate fp32 copy.
* **Optimizer and replicas.** Start each expert all-gather when its owner finishes that matrix. The first backward of the next step overwrites the full expert accumulator, including idle experts. This lets the momentum kernel read gradients without clearing them in place. Scale the first Gram matrix and its polynomial in place with the original conversions. Keep all five Newton–Schulz iterations. Compute both cross-rank checksum statistics in fp64 in one pass over the data. The checksum reduction order has no effect on the gradient calculation. Compile this module at startup and retain the allocator’s reusable segments after each comparison. On one owner, this cut check time from 36–40 ms to 7 ms.
* **Batch preparation.** Gather the 32 rows for each rank once and take four-row views. This lowered batch preparation from 5.45 ms to 1.03 ms on the host-resident corpus. I compared every input, target, mask and byte count on full and partial batches.

## Quality on held-out text

Each validation job ran the native training step 20 times per model and scored 3,071,879 held-out targets in 432 rows. Each model saw the same 20,967,602 scored training targets. The trainer weights the six held-out losses by the corresponding source's token share of the training mix. It weights bits per byte by byte share. All runs used the same starting seed. The loss differences below are tuned minus segmented, in nats per target. The training columns give the largest absolute difference over **all** steps, including warmup.

| Job | Candidate | Main | MTP | Segmented validation | Tuned validation | Change | Largest source difference |
|---|---|---:|---:|---:|---:|---:|---:|
| 3403257 | R9 | 0.0000696 | 0.0000267 | 8.834368 | 8.834333 | −0.0000350 | 0.0000682 |
| 3403632 | R14 | 0.0000420 | 0.0000162 | 8.834357 | 8.834325 | −0.0000322 | 0.0000460 |
| 3403702 | R20 | 0.0000410 | 0.0000124 | 8.834354 | 8.834332 | −0.0000222 | 0.0000425 |
| 3403741 | R20 | 0.0000973 | 0.0000487 | 8.834304 | 8.834362 | +0.0000581 | 0.0000761 |
| 3403741 | R20 profiled | 0.0000630 | 0.0000239 | 8.834304 | 8.834357 | +0.0000535 | 0.0000747 |

The held-out runs check each of 15 KDA layers and 10 heads on rank 0 on the last micro-batch of steps 1, 11 and 20. The checks include write strengths, decay, output gates and the normalization of all 81 depth mixtures. The uninstrumented R14 and R20 held-out pairs had no idle experts, and the recorded head means agreed within 0.0001 after logging to four decimal places.

A third R20 run in 3403741 collected the final CUDA profile. All 17 timed steps including the event instrumentation averaged 23.099% MFU by the same throughput definition. Its weighted validation loss differed from that job’s uninstrumented R20 run by −0.0000046 nats per target.

Both uninstrumented R20 comparisons matched the `1e-4` tolerance for all main and MTP losses and the weighted validation loss. The largest training difference came close to that limit. The validation changes had opposite signs. For scale, across four validation jobs the segmented reference alone ranged from 8.834304 to 8.834368. The tuned and original runs sometimes selected different experts after successive updates. In 3403741 the peak expert load divided by the mean differed by up to 0.714 between the two uninstrumented runs, with zero idle experts.

The native kernels can take slightly different routes even when starting with the same weights and data. For example, the **two segmented baselines** in 3403257 and 3403615 differed by up to 0.000134 in the first 20 training losses. The controlled gradient checks below isolate the implementation from this variation. These short comparisons cover the beginning of the 100-step learning-rate warmup. They cannot establish convergence, downstream performance or effects of the larger global batch after billions of tokens.

## Numerical checks

The controlled test uses full 1,280-wide weights, nonzero output projections and identical input rows. It first runs the reference twice. FA4 backward uses atomics. In the controlled FA4 tests the second reference and the candidate have to reproduce every Q, K, V, output, output-gradient and log-sum-exp tensor exactly before receiving the saved reference derivatives. All speed and held-out comparisons run the native backward independently.

For R20 in jobs 3403693, 3403711 and 3403713, the table shows the worst relative norm error and the largest elementwise absolute error across 266 parameter slices. Each slice has to clear the same `1e-4` threshold as in the sharding check. Main loss, routing counts and every KDA statistic matched exactly. Raw comparisons are in `results/tune/r20/`. R14 in 3403614 and 3403706 gave similar results.

| Rows per GPU | Accumulated micros | Attention control | Max relative | Max absolute |
|---:|---:|---|---:|---:|
| 1 | 1 | Math SDPA | 2.56e-6 | 8.17e-13 |
| 2 | 1 | FA4 replay | 2.56e-6 | 1.11e-12 |
| 3 | 1 | FA4 replay | 2.66e-6 | 6.96e-13 |
| 4 | 3 | FA4 replay | 3.55e-6 | 2.22e-12 |
| 4 | 8 | FA4 replay | 3.57e-6 | 3.07e-12 |
| 4 | 8 | Independent math SDPA | 3.57e-6 | 3.33e-12 |

The last test uses independent forward and backward calls for each of the two KV groups in each complete 8,192-token row, with recomputation in backward. No derivatives are shared in this test. The MTP loss differed by 9.60e-7, with identical gradients for the MTP parameters. I traced the difference in 3403733. Every one of the 262,144 individual MTP losses matched, including masked positions. PyTorch's NLL reduction and the ordinary sum differed by one fp32 increment in 21 of 64 groups. Applying the original reduction to the tuned values recovered the original sum exactly. This reduction affects only the logged scalar. The optional math test now uses page-locked CPU memory for the reference gradients. Earlier attempts ran out of device memory while holding the independent reference. The standard trainer never uses that test-only allocation.

Gradient differences were confined to expert weights and the input embedding. They come from fp32 reduction order and sparse embedding atomics. I kept the original precision policy, including the original sigmoid, activation, normalization and attention operations. I introduced no new numerical approximation or lower-precision arithmetic. The CUDA special-function instructions that implement the original KDA, Quack and expert kernels remain in use. FAST20.md identifies the corresponding operations.

I also tested eight accumulated micro-batches with 72 attention calls. In R12, two auxiliary KDA gradient slices each differed by one fp32 entry. A sparse test of the eight partial products reproduced the reduction-order difference. I made the sum sequential in the order used by cuBLAS. The eight-micro comparison in 3403585 then reproduced all KDA gradients exactly. The largest relative error in any slice was 3.57e-6.

The baseline expert preparation kernel sometimes drops neighboring gradient entries when it clears them during the same launch. Job 3403213 reproduced inconsistent partial norms even between two baseline calls. In 3403230, 3403327, 3403614 and 3403693, the read-only version matched every expected momentum and Nesterov value across twelve repeats at each of two scales, including idle and zero-gradient cases. Five Newton–Schulz iterations produced identical bf16 results to the original iterations on identical inputs. The default optimizer path is unchanged.

The four-GPU test in 3403726 poisoned every unowned row of both full-sized expert tensors. With zero, one or both transfers started early, every entry matched the owner's data. The replica check detected and repaired three deliberately damaged values, including the last entry of the 4,194,304,000-element gate/up tensor. When assembling a checkpoint in host memory, every entry in the master weights and momentum tensors matched its owner. This test stopped before saving to disk. I have not tested a file-based restart or long training run.

The original suites passed in jobs 3403616 and 3403712 with shell pipeline failures propagated, including the KDA, depth-mixing, recomputation, 16-layer, 20-layer and segmented checks. I also checked the log for exceptions. The legacy unit tests include additional tensor shapes, including the older 32k segmented kernel. Every training-step measurement in this follow-up used 8,192 positions per row. I released large comparison tensors in the test harness because the previous harness had caught out-of-memory exceptions and still returned success. The existing check suite and the new model comparison test different things. The original `check.py real w20` prints some poor gradient cosines between its different backends even before these changes. Its loss pairs were already present in 3399713. Treat those diagnostics as a limitation. The matched tests above hold the backend, token order and weights fixed. The checks exercise every KDA layer and head to catch silent loss of write strength, decay or output gate activity.

## What I ruled out

* More rows per micro-batch increased memory pressure. Offloading, replaying extra activations, or overlapping different micro-batches did not improve the complete combination enough to keep them. The four-row path starts gradient communication during the final backward. Splitting each layer across four owners and updating as soon as its gradients arrived gave 730–735 ms versus 735 ms for an earlier frozen last micro-batch with optimizer. The small difference did not justify another checkpoint layout.
* I discarded a version which combined MTP gradients into only two groups. It changed a gradient by 0.00393 relative despite a loss difference under 1e-6. An early shared-memory depth kernel also failed a repeat comparison and was replaced.
* The padded auxiliary KDA projection changed over a million bf16 values with exactly two rows. That shape uses the original 266-column product and pads the result. All four shapes run in the test suite.
* Alternative attention tiles, a CUDA graph, staging token inputs before each expert product, tensor-map multicast and fusing the separate key and value derivative passes failed to improve the measured full path or lost in the isolated test. Limiting NCCL to 4, 6, 8, 12, 16, 24 or 32 thread blocks did not improve total time either. Four blocks slowed the last micro-batch and update from 671 to 896 ms in job 3403508.

## Testing cost

The 23% follow-up used **28,589 GPU-seconds (7.9414 of 8 GPU-hours)**, leaving 211 GPU-seconds. I counted every allocation on Olivia from `sacct -X` using elapsed seconds times allocated GPUs, including 2,219 GPU-seconds from unsuccessful tests. The ledger includes 33 failed experiments, 1 timeout and 5 cancellations. Four cancellations happened before allocation and cost zero. See EXPERIMENTS.md for diagnoses and decisions. Job 3403741 used 689 seconds on each of four GPUs. All 189 Slurm records are in `results/tune/slurm.csv`. The earlier three-step experiment used 7,500 GPU-seconds (2.0833 GPU-hours) under its separate six-hour budget. Both studies together used 10.0247 GPU-hours.

## Adoption

The implementation is opt-in. I left the training project and its data unchanged. The files below are relative to `cdx_pretrain_and_sft/`. Use the version of the training tree that was copied on 22 December. The manifests give the exact source and destination paths.

| Starting point | Runtime patch | Files to copy instead |
|---|---|---|
| Original 20-layer implementation | `full.patch` | All 25 paths in `full.files` |
| Earlier nine-file `adopt.patch` already applied | `tune.patch` | All 21 paths in `tune.files` |
| Either updated tree, if running the tests | `verify.patch` | All 22 paths in `verify.files` |

For example, apply the complete change once from the `ratmodel` Git root. The first command checks compatibility without modifying the tree. Run these commands from the parent directory containing both agent folders. Use `tune.patch` in both commands if the earlier patch was applied.

```bash
git apply --check --directory=pretrain_and_sft cdx_pretrain_and_sft/full.patch
git apply --directory=pretrain_and_sft cdx_pretrain_and_sft/full.patch
```

For a file copy, the equivalent command from the same directory is

```bash
rsync -a --files-from=cdx_pretrain_and_sft/full.files cdx_pretrain_and_sft/ pretrain_and_sft/
```

Use the matching manifest from the table. Do not sync this entire working directory. The optional test patch can be applied once after either runtime patch. For a review of the CUDA kernels, stream dependencies and precision constraints, see FAST20.md.

The code includes all files in `src/cuda20/`, including `kda.cuh`. Keep the Olivia environment used for these tests, with PyTorch 2.9.1+cu129, FA4, Quack 0.3.9, CUDA compilation for SM90a and the existing venv. The launcher sets `PYTORCH_ALLOC_CONF=expandable_segments:True` with `shard=2`. The model builds its libraries in the cache on the first use. I verified both patch and copy routes against clean temporary trees, including file modes, hashes, Python compilation and the launcher's generated command. I ran the trainer directly via the existing batch wrapper for testing. I did not submit a production run.

The matching arguments for `scripts/launch.py`, after a run name, are

```text
on=olivia gpus=4 data=mix_v3_t8192 n_layer=20 kv_ratio=5 ctx=8192 batch_seqs=128 micro_seqs=4 mtp=1 kda_segments=-1 shard=2 fast20=1 lr=0.002639 weight_decay=0.3 bias_rate=0.003 steps=29400
```

At this horizon the trainer scales that learning rate to 0.001741. These arguments reproduce the model and optimizer settings. The launcher's usual evaluation, sampling and checkpoint defaults still apply. Its existing Slurm time heuristic requests 62 hours and 38 minutes for these arguments. That request was checked offline. The measured step times use the benchmark wrapper with sampling and checkpointing off. The horizon covers 30.83 billion packed positions and the 32B figure is a throughput projection. Decide the production horizon and batch-size policy separately. To return to the segmented implementation, omit `fast20=1` and keep `kda_segments=-1`. To reproduce only the first study, use the nine archived files under `segmented/` or the original `adopt.patch`.

## How to reproduce the tests

Use separate one-GPU and four-GPU allocations with the Olivia batch wrapper, as in scripts/run.sbatch. Run these commands from the updated code tree inside the container. Use new result directory names for new measurements. The one-GPU tests can run as separate jobs.

```bash
bash scripts/tune/legacy.sh
bash scripts/tune/check.sh controls
export PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -u scripts/tune/compare.py --rows 4 --micros 8 --seed 657 --replay --strict --out results/tune/controls/eight
python3 -u scripts/tune/compare.py --rows 4 --micros 8 --seed 7123 --row-math --strict --out results/tune/controls/math8
```

The MTP reduction diagnostic uses the last command with `scripts/tune/audit_ce.py` replacing `scripts/tune/compare.py` and a fresh `--out` path. It expects exactly eight four-row micro-batches and a 0.3 auxiliary weight.

The following four-GPU command runs all its cases in one job. It evaluates the two models at the same step using the same held-out sets. The 64-row case is for timing alone.

```bash
bash scripts/tune/measure.sh paired8k qualityFast:20:128:4:2:fast20=1 qualityBase:20:128:4:2 old64:12:64:4:2
PYTHONPATH=. python3 scripts/tune/paired.py --quality results/tune/paired8k/{qualityBase,qualityFast}.json
```

For the independent repeat with a separate profile, and for the synthetic transfer and checkpoint test, run the following on four GPUs.

```bash
bash scripts/tune/measure.sh repeat8k qualityBase:20:128:4:2 qualityFast:20:128:4:2:fast20=1 qualityProfile:20:128:4:2:fast20=1
python3 scripts/tune/breakdown.py results/tune/repeat8k/qualityProfile.json
PYTORCH_ALLOC_CONF=expandable_segments:True python3 -u scripts/tune/replicas.py --gpus 4
```

## How to audit a result

The data in results/tune/start and results/tune/try1 include the trainer JSON and CUDA event samples. Run the following from the code root.

```bash
python3 scripts/tune/breakdown.py results/tune/start/profile.json
python3 scripts/tune/breakdown.py results/tune/try1/profileFast.json
PYTHONPATH=. python3 scripts/tune/paired.py results/tune/try1/{profileOld,profileFast}.json
PYTHONPATH=. python3 scripts/tune/paired.py --quality results/tune/trip20/{qualityBase,qualityFast}.json
python3 scripts/tune/errors.py results/tune/r20/{math,two,three,replay,eight,math8}.json
sha256sum -c fast20.sha256
```

The audit recalculates MFU, verifies tokens and bytes, compares loss curves and checks for resynchronizations. The per-job results live in `results/tune/<case>/audit.json`. Aggregates for the full suite are in `comparisons.csv`, `differences.csv`, `profiles.csv`, `controls.json` and `quality.json` under `results/tune/`. Held-out records come from the trainer’s JSONL log, since these short runs stop before the full schedule ends. Main loss covers all ranks. The ordinary trainer logs MTP loss on rank 0. Single-GPU synthetic timings serve only to select candidates. A separate frozen-parameter test also includes one owner’s optimizer state. Neither timing is an MFU result.

## Kernel references

For the Hopper prototypes I used [NVIDIA’s PTX instruction and matrix layout reference](https://docs.nvidia.com/cuda/parallel-thread-execution/). I checked the operation order against PyTorch 2.9.1’s [CUDA reductions](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Reduce.cuh), [embedding implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Embedding.cu), [embedding gradient](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/EmbeddingBackwardKernel.cu) and [SiLU derivative](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/ActivationSiluKernel.cu).

I checked the [PyTorch 2.9.1 NCCL options](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/distributed/c10d/init.cpp) for the collective scheduling tests. The short tests followed [Olivia’s job type guidance](https://documentation.sigma2.no/jobs/job_types/olivia_job_types.html).
