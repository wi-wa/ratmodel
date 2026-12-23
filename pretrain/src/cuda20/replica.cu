#include <cuda_runtime.h>
// Compute both fp64 checksums in the same memory pass. The output is
// two doubles per 8192 bytes, bounded even for the 8.4 GB w_gu stack.
namespace replica {
using us = unsigned short;
__device__ __forceinline__ double2 reduce(double2 x) {
#pragma unroll
    for (int k = 16; k; k /= 2) {
        x.x += __shfl_down_sync(0xffffffffu, x.x, k);
        x.y += __shfl_down_sync(0xffffffffu, x.y, k);
    }
    return x;
}
template <class T, int P> __global__ void partial(const T *__restrict__ in, long long n, double2 *__restrict__ out) {
    __shared__ double2 warp[8];
    double2 v = {};
    constexpr int C = 16 / sizeof(T);
    long long start = ((long long)blockIdx.x * 256 * P + threadIdx.x) * C;
    if (start + (P - 1) * 256 * C + C <= n) {
#pragma unroll
        for (int i = 0; i < P; ++i) {
            uint4 item = *reinterpret_cast<const uint4 *>(in + start + i * 256 * C);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                float x;
                if constexpr (C == 4)
                    x = reinterpret_cast<float *>(&item)[c];
                else
                    x = __uint_as_float((unsigned)reinterpret_cast<us *>(&item)[c] << 16);
                v.x += double(x);
                v.y += double(fabsf(x));
            }
        }
    } else {
        for (int i = 0; i < P && start + i * 256 * C < n; ++i) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                long long j = start + i * 256 * C + c;
                if (j < n) {
                    float x;
                    if constexpr (C == 4)
                        x = in[j];
                    else
                        x = __uint_as_float((unsigned)in[j] << 16);
                    v.x += double(x);
                    v.y += double(fabsf(x));
                }
            }
        }
    }
    v = reduce(v);
    if (threadIdx.x % 32 == 0)
        warp[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        double2 a = threadIdx.x < 8 ? warp[threadIdx.x] : make_double2(0., 0.);
        a = reduce(a);
        if (!threadIdx.x)
            out[blockIdx.x] = a;
    }
}
} // namespace replica
extern "C" int partials(const void *x, double2 *out, int fsize, int low, int high, cudaStream_t s) {
    // Decompose the element count so that no ctypes int can overflow.
    long long n = ((long long)high << 30) + low;
    if (((size_t)x) % 16 || n <= 0 || (fsize != 2 && fsize != 4))
        return -1;
    int blocks = (n * fsize + 8191) / 8192;
    if (fsize == 2)
        replica::partial<replica::us, 2><<<blocks, 256, 0, s>>>((const replica::us *)x, n, out);
    else
        replica::partial<float, 2><<<blocks, 256, 0, s>>>((const float *)x, n, out);
    return cudaGetLastError();
}
