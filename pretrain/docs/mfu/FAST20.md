# Maintaining the fast20 implementation

This is an implementation of the existing 20-layer, 8,192-token, MTP training step. The timing and comparisons are in [TUNE.md](TUNE.md). [DESIGN.md](DESIGN.md) explains the original segmented KDA kernel used as the reference. The specializations here depend on one Hopper GPU per process, the Olivia container and a particular set of cuBLAS, Quack and FA4 kernels.

## Entry points and scope

`scripts/train.py` selects `src/fast20.py::Fast20Model` when `fast20=1`. The base class still owns the layer schedule, attention, head losses, activation slots and gradient-reduction callbacks. The optimizer still reads the original master weights, gradients and moments. No fast20 cache is part of a checkpoint. The loader, tokenizer, objective, mask and log probabilities have the same definitions. Keep the matched configuration in TUNE.md when reproducing the result.

The training benchmark uses four rows per micro-batch. Smaller batches of one to three rows also occur in the validation iterator. The path requires complete 8k rows and the usual loss masks. Document-reset attention, 32k, streamed expert gradients and the optional extra recomputations from the earlier experiment belong to the original model path with `fast20=0`. A change to the shapes, number of visits, backend or tensor-core precision settings needs a new comparison. In particular, a multiple of 16 alone does not imply that cuBLAS will use the same summation order.

## KDA data flow

One row and head contain 512 successive chunks of 16 tokens. (There are 10 heads.) The forward scan holds a 128 × 128 state in fp32. Each block has four consumer warps and a loader warp. Each consumer owns sixteen value coordinates across all the keys. Two blocks suffice for a row and head.

1. `gates.cu` applies the causal filters, normalization, write strengths and decay. It produces the same two 16 × 16 inner matrices as the base implementation. The forward prefetches two rows of filter inputs, while the backward replay prefetches four. Only the replay needs to retain the two inverse normalization factors. The forward saves the inner matrices and the ungated recurrent outputs. It also saves the exact state after chunk 256, counting from one.
2. In `scan.cu`, each forward state read projects onto K and Q. The loader places one 16 × 64 box of K next to the corresponding Q box. The warp group can then compute both projections using 64 × 32 instructions. The two smaller matrices are fetched while these instructions execute. Each 16-key slice is still visited in order. The serial state update stays in fp32 with the same bf16 operands.
3. In the backward pass, input and gate recomputation can start before the router gradient has finished. The expert cache carries a reference to the adjacent KDA cache for that particular visit. Main-stream storage stays live while the second stream uses it. The main stream joins before reading the result.
4. Two independent computations now run concurrently. The main stream restores the bf16 state checkpoints and the write vectors by replaying both halves of the row. The worker stream runs the reverse state adjoint and saves the derivative at two internal boundaries. It computes the value gradients for the entire row. It needs neither the checkpoint table nor the write vectors.
5. The remaining matrix gradients use three reverse segments of 171, 171 and 170 chunks. With the value gradients fixed, the state derivative of one key depends only on that key. Each warp now owns 16 keys and all 128 values. The last checkpoint of a segment is the first checkpoint in its right neighbor. The segment at the right edge starts with a zero derivative.
6. The worker can run the V filter derivative while the main stream computes matrix gradients. The Q and K derivatives reuse the same raw filter inputs in opposite temporal orders. The two writes to the large projection gradient are disjoint by channel. Join both before reducing any of the filter parameters.

The forward midpoint costs 2.5 MiB per KDA visit at four rows. The temporary table of 512 rounded checkpoints costs 640 MiB for one backward layer. It is released before the next layer. The backward scan and independent column pass each use at most 37,888 bytes of shared memory per block. Preserve the register and shared-memory checks when retuning. A serialized warp-group instruction, a spill or one fewer resident block can wipe out a small arithmetic gain.

A standalone CUDA 13.0.88 device build for SM90a reported 158 registers for the forward scan, 119 for restore, 122 for the reverse adjoint, 215 for the column pass and 50 for the auxiliary derivatives. The 80 kernel entry points compiled without spills. The full list is in `results/tune/ptx.csv`. The container's compiler and future toolchains may allocate registers differently.

## Expert and depth dependencies

* `tokens.cu` preserves tie ordering and stable token order within each expert. Expert 0 is pinned and dense. Its input rows are in token order. The same table of 64-row tiles serves forward and activation backward.
* `experts.cu` forms gate and up together and writes both the saved pre-activation and the gated result. Each derivative reads the corresponding pre-activation before replacing it with its gradient. Inactive rows of a final partial tile may never read past the end of the expert.
* `moe20.py` records two routed weight products on a looped layer and computes their sum with the third visit in one launch. The order of visits and tokens is fixed. The single fp32 accumulation can differ by a few parts per million from three separately rounded products. The pinned product is accumulated separately. Layers visited once use Quack directly.
* The down-weight product reads the residual gradient. Save copies for earlier visits because depth backward will overwrite that slot. An event protects the final live reader of that gradient. Gate/up weights can continue running through the expert depth calculation. Join before the sequence-layer reduction callback. Every pending list must be empty at the end of backward.
* `mix.cu` starts a new partial sum every eight sublayers. Completed source blocks have immutable inverse RMS values. Backward immediately updates the needed partial sum and defers older sources until the block boundary, preserving each ordered bf16 addition. The shared-memory release includes all 160 readers and an async proxy fence. Releasing on the first warp to finish caused an intermittent full-model error even though the individual operation passed.

## Rounding and updates

Existing special-function instructions remain in use. The initial KDA implementation in `src/cuda/kda.cu` already uses `ex2.approx.ftz`, `rcp.approx.ftz` and `lg2.approx.ftz`. The Quack 0.3.9 expert forward uses the fp32 tanh instruction in `quack/activation.py`. Its backward here continues to use the same sigmoid evaluation as `dswiglu_k` in `src/cuda/moek.cu`. Do not replace one with the other. The reference has two different formulas, and even a small change at a bf16 boundary can change routing in a later layer.

The padded KDA input projection uses the original 266-column product at two rows. Elsewhere padding is confined to multiplication by zero. For the input derivative, six leading zeros align the short part that is reduced first. For the auxiliary weight product, eight consecutive partials are accumulated left to right before rounding to bf16, then added to the fp32 gradient. The three-row case takes the original product directly.

The output projection adds the residual after the product's bf16 rounding. The attention gate pair keeps the two successive rounded gradient updates. The MTP autograd helpers in `mtp20.py` compute independent 4,096-token weight products and embedding gradients, then apply the original bf16 additions in order. The two cross-entropy kernels preserve their respective per-position reduction trees. The logged sum for MTP uses `Tensor.sum` on each group. The original NLL sum can differ in the last place. Nothing in the gradient calculation reads that sum.

`reset_after_step` clears all counters and nonexpert gradients. The first subsequent backward overwrites each expert accumulator, including idle experts. This permits read-only access to those gradients during momentum preparation. All five Newton–Schulz iterations run. Each owner publishes the bf16 working copy as soon as its matrix is ready. The two all-gathers and ordinary nonexpert broadcasts must finish before the next forward. Replica checks retain both fp64 statistics and the original correction behavior.

## Verification order

Run `scripts/tune/check.sh` on one Hopper. It compares isolated forward and backward tensors, checks momentum and the full Newton–Schulz result, then compares full-model activations, losses, routing counts and gradients. The strict gradient threshold is a relative norm of 1e-4 per parameter slice. A nonzero reference gradient becoming zero is also a failure. The replay control requires exact equality of the six inputs to every FA4 backward call. It exists only in the test harness.

For controls at the full eight micro-batches, use the following commands inside the same environment on one Hopper with 160 GB of host memory. Each run compares 266 parameter slices, including the gradients accumulated over the three visits to each looped layer.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -u scripts/tune/compare.py --rows 4 --micros 8 --seed 657 --replay --strict --out results/tune/eight
python3 -u scripts/tune/compare.py --rows 4 --micros 8 --seed 7123 --row-math --strict --out results/tune/math8
```

The replay case stores the attention tensors in host memory. The second command uses independent PyTorch math attention in each model. It splits only the independent batch and KV-head dimensions of attention. All five queries sharing a KV head see the entire 8,192-token row. The test recomputes each group in autograd during backward to fit the full score matrix. It clears unused memory after each micro-batch. Neither control runs during training.

The math test keeps the reference gradient tensors in pinned host memory. In the same command, substituting `scripts/tune/audit_ce.py` for `scripts/tune/compare.py` checks all 64 MTP loss groups, separating individual losses from their reporting sum. Pick a fresh output file each time.

The separate `scripts/tune/replicas.py --gpus 4` control constructs a synthetic full-size owner layout without a corpus. Each process checks all entries after the normal gather and after starting one or both all-gathers early. One process then alters two weights and a bias in this fixture. Expect exactly one repair across all three tensors. The test also assembles and checks both CPU expert stacks without writing a checkpoint.

Use independent native FA4 calls and the real packed batches for quality and speed. Compare within one job and inspect the final replica check, per-head gate health, main and auxiliary losses and held-out scores. In particular, the loss alone cannot certify that every KDA layer still contributes. Keep queue time, allocator reservations and CPU compilation separate from the step measurements. The Slurm budget includes all allocated time.
