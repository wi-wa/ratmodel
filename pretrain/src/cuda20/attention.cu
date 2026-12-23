// Add the two GQA gate contributions in one pass over dU. Pad each
// product independently to K=16. Each dot accumulates into zeros before
// adding dU. Keep the two distinct round-to-nearest-even bf16 stores.
#include <cuda_runtime.h>
using bf = unsigned short;
using ui = unsigned int;
__device__ __forceinline__ ui pack(float a, float b) {
    ui r;
    asm volatile("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
__device__ __forceinline__ void prod(float *c, ui *a, ui b, ui d) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b), "r"(d));
}
template <int COLS, int NW>
__global__ void add_g(bf *__restrict__ u, const bf *__restrict__ d1, const bf *__restrict__ d2,
                      const uint4 *__restrict__ wt) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int row = blockIdx.x * 16 + g, col = (blockIdx.y * NW + warp) * COLS;
    ui a[4] = {}, b[4] = {};
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        int i = row + y * 8;
        ui z = reinterpret_cast<const ui *>(d1)[i];
        a[y] = t == 0 ? z : 0;
        b[y] = reinterpret_cast<const ui *>(d2)[i * 5 + t];
        b[y + 2] = t == 0 ? reinterpret_cast<const ui *>(d2)[i * 5 + 4] : 0;
    }

    __shared__ __align__(16) bf scratch[NW][16 * COLS];
    auto addr = [&](int r, int c) { return &scratch[warp][r * COLS + ((r % (COLS / 8)) * 8 ^ c)]; };
    bf *base = u + blockIdx.x * 16 * 1280 + col;
#pragma unroll
    for (int i = 0; i < COLS / 16; ++i) {
        int off = (32 * i + lane) * 8;
        int r = off / COLS, c = off % COLS;
        unsigned ad = __cvta_generic_to_shared(addr(r, c));

        asm volatile("cp.async.cg.shared.global [%0], [%1],16;" ::"r"(ad), "l"(base + r * 1280 + c) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    uint4 R[COLS / 8];
#pragma unroll
    for (int i = 0; i < COLS / 8; ++i)
        R[i] = wt[(col + 8 * i + g) * 4 + t];
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
#pragma unroll
    for (int i = 0; i < COLS; i += 16) {
        ui d[4];
        ui ad = __cvta_generic_to_shared(addr(lane % 16, i + lane / 16 * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                     : "r"(ad)
                     : "memory");
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint4 r = R[i / 8 + j];
            float x[4] = {}, y[4] = {};
            prod(x, a, r.x, r.y);
            prod(y, b, r.z, r.w);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ui initial = d[2 * j + k];
                ui tmp = pack(__uint_as_float(initial << 16) + x[k * 2],
                              __uint_as_float(initial & 0xffff0000u) + x[k * 2 + 1]);
                d[2 * j + k] =
                    pack(__uint_as_float(tmp << 16) + y[k * 2], __uint_as_float(tmp & 0xffff0000u) + y[k * 2 + 1]);
            }
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" ::"r"(ad), "r"(d[0]), "r"(d[1]),
                     "r"(d[2]), "r"(d[3])
                     : "memory");
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < COLS / 16; ++i) {
        int off = (32 * i + lane) * 8;
        int r = off / COLS, c = off % COLS;
        *reinterpret_cast<uint4 *>(base + r * 1280 + c) = *reinterpret_cast<const uint4 *>(addr(r, c));
    }
}
extern "C" int add_gates(bf *u, const bf *d1, const bf *d2, const uint4 *wt, int n, cudaStream_t s) {
    if (n % 16)
        return -1;
    add_g<32, 4><<<dim3(n / 16, 10), 128, 0, s>>>(u, d1, d2, wt);
    return cudaGetLastError();
}
