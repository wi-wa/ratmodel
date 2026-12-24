# Exact KDA replay

The opt-in path targets the looped 128-dimensional heads already using KDA recomputation. Each state is an array of 128 keys by 128 values, stored transposed in registers. Eight warps split the 128 value columns. No value column depends on another in the recurrent update.

## Splitting the chain

Each segment contains an integer number of 16-token chunks. The original forward already runs twice per training pass. The first forward computes outputs and saves the fp32 state at the start of each internal segment. It omits the per-chunk bf16 checkpoints and writes. The second forward starts one CUDA block for every row, head and segment. Each block restores its fp32 seed (zero for the first segment) and replays the same chunk arithmetic. The result includes every bf16 chunk checkpoint and every write needed by backward. The extra persistent storage per pass is 65,536 bytes per internal boundary per chain. Four rows, ten heads and three segments require 5 MiB per pass.

Backward has its own boundary problem. For a chunk with output cotangent D and arriving state cotangent R, the quantities that determine the next cotangent are

```
P     = Gam * R
dU    = kt @ P + Aq.T @ D
Z     = M.T @ dU
Rprev = P - kb.T @ Z + qb.T @ D
```

The reverse stitch only evaluates these products and stores Rprev at boundaries. It needs neither the forward state nor the writes. The parallel reverse replay uses one block per segment to compute the remaining derivatives, including the contribution of future tokens to log decay. The first chunk processed in each reverse segment reads the forward checkpoint just outside its right boundary. Document resets still apply on either side of a segment boundary. The reverse kernel uses the same reduction order for the log decay gradient as the original four-warp block, pairing adjacent warps before the XOR shuffles.

The two stitches each retain a serial dependency. An affine prefix product would change the rounding inside that dependency. The measured timings include both stitches and all segment work.

## Hopper implementation

`src/cuda/segments.cu` uses double buffered async copies and XOR-swizzled 16-byte vectors for matrix loads. One thread holds 64 fp32 state entries. The compact reverse replay reuses shared memory for the input tiles, the eight warps' contributions to decay gradients and the exchange of state gradients from value ownership to key ownership. U lies above the 32 KiB exchange area so it survives the exchange. No new kernel requests more than 36,864 bytes per block.

`kda_segments=-1` aims for at most 128 blocks in the two parallel replays. Crossing a resident-block limit requires another wave. On the tested Olivia GPU the four-row 8k case is fastest of the tested settings at three segments. Eight rows use a single segment with the original backward. `kda_segments=0` selects the original recurrence at every width.
