#pragma once
// Shared KDA operations from ../cuda/kda.cu and ../cuda/segments.cu.
// Preserve the original rounding, including the tie rule for bf16 stores.
#include <cuda_runtime.h>
typedef unsigned short bf16;
namespace kda {
constexpr int C = 16; // tokens per chunk

__device__ __forceinline__ float ld(const bf16 *p) { return __uint_as_float((unsigned int)(*p) << 16); }

__device__ __forceinline__ void mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bfr(float x) { return (__float_as_uint(x) + 0x8000u) >> 16; } // to bf16, nearest
__device__ __forceinline__ unsigned pack(float lo, float hi) {
    return __byte_perm(__float_as_uint(lo) + 0x8000u, __float_as_uint(hi) + 0x8000u, 0x7632);
}
__device__ __forceinline__ unsigned word(const bf16 *m, int ld, int row, int col) {
    return *reinterpret_cast<const unsigned *>(m + row * ld + col);
}
// two accumulator tiles side by side (n = 0: inner 0..7, n = 1: inner 8..15) as a left operand
__device__ __forceinline__ void as_left(unsigned *a, const float *c0, const float *c1) {
    a[0] = pack(c0[0], c0[1]);
    a[1] = pack(c0[2], c0[3]);
    a[2] = pack(c1[0], c1[1]);
    a[3] = pack(c1[2], c1[3]);
}

__device__ __forceinline__ void cp16(void *dst, const void *src) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NPEND> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NPEND) : "memory");
}
namespace seg {
constexpr int D = 128, M = 16 * D;
// XOR the vector column with the low 3 bits of the row. An 8x8 b16 matrix
// then occupies eight banks of 16 bytes with no bank collisions.
__device__ __forceinline__ int offset(int row, int vec) { return row * D + ((vec ^ (row & 7)) * 8); }

// Right operands, m16n8k16 in pairs. Direct: two groups of 8 tokens,
// 16 contiguous keys. Transposed: two groups of 8 keys, 16 tokens.
// The transposed left operand V^T has its middle two fragments exchanged.
// The tensor map holds each half of a row in a separate 16x64 box.
template <bool Box> __device__ __forceinline__ int layout(int row, int vec) {
    if constexpr (Box)
        return (vec / 8) * 1024 + row * 64 + ((row ^ vec) & 7) * 8;
    return offset(row, vec);
}

template <bool Trans, bool Left = false, bool Box = false>
__device__ __forceinline__ void tile(unsigned *a, const bf16 *p, int x, int lane) {
    const int row = (lane & 7) + ((Trans && !Left) ? (lane & 8) : ((lane >> 1) & 8));
    const int vec = 2 * x + ((Trans && !Left) ? (lane >> 4) : ((lane >> 3) & 1));
    unsigned addr = __cvta_generic_to_shared(p + layout<Box>(row, vec));
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                     : "r"(addr)
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                     : "r"(addr)
                     : "memory");
}

template <bool Box = false> __device__ __forceinline__ void store_t(bf16 *p, const unsigned *a, int x, int lane) {
    unsigned addr =
        __cvta_generic_to_shared(p + layout<Box>((lane & 7) + ((lane >> 1) & 8), 2 * x + ((lane >> 3) & 1)));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a[0]),
                 "r"(a[1]), "r"(a[2]), "r"(a[3])
                 : "memory");
}
__device__ __forceinline__ void small(float c[2][4], unsigned *a, const bf16 *m, int g, int t) {
#pragma unroll
    for (int n = 0; n < 2; ++n)
        mma(c[n], a, word(m, 16, 8 * n + g, 2 * t), word(m, 16, 8 * n + g, 2 * t + 8));
}
// Restart tensor: [chain][internal boundary][value slab][8-key tile][lane][4].
__device__ __forceinline__ long long boundary(int chain, int nseg, int idx, int slab, int lane) {
    return ((((long long)chain * (nseg - 1) + idx) * 8 + slab) * 16) * 32 + lane;
}

__device__ __forceinline__ unsigned tr8(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
__device__ __forceinline__ void inner_t(float c[2][4], const unsigned *a, const bf16 *p, int g, int t) {
#pragma unroll
    for (int n = 0; n < 2; n++)
        mma(c[n], a, tr8(word(p, 16, g, 8 * n + 2 * t)), tr8(word(p, 16, g + 8, 8 * n + 2 * t)));
}
} // namespace seg
} // namespace kda
