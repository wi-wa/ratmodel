#include <cuda_runtime.h>

namespace head {
using b = unsigned short;
__device__ __forceinline__ float from_b(b x) { return __uint_as_float((unsigned)x << 16); }
__device__ __forceinline__ b to_b(float x) {
    b v;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(v) : "f"(x));
    return v;
}
__device__ __forceinline__ float cast(float v) { return from_b(to_b(v)); }
__device__ __forceinline__ float sum(float x) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1)
        x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}
template <int V> struct alignas(2 * V) Block {
    b a[V];
};
template <int V, bool Back>
__global__ void rms(const b *__restrict__ x, const b *__restrict__ dy, b *__restrict__ out, float *__restrict__ rms,
                    float eps, int n, const b *skip) {
    constexpr int D = 1280, K = D / 32 / V;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n)
        return;
    int lane = threadIdx.x % 32;
    int start = row * D / V + lane;
    float p[V] = {}, d = 0;
    Block<V> src[K], g[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        int o = start + i * 32;
        src[i] = reinterpret_cast<const Block<V> *>(x)[o];
        if constexpr (Back)
            g[i] = reinterpret_cast<const Block<V> *>(dy)[o];
    }
#pragma unroll
    for (int i = 0; i < K; ++i) {
#pragma unroll
        for (int j = 0; j < V; ++j) {
            float v = from_b(src[i].a[j]);
            float t = Back ? cast(v * from_b(g[i].a[j])) : v * v;
            p[j] += t;
        }
    }
    {
#pragma unroll
        for (int j = 0; j < V; ++j)
            d += p[j];
    }
    d = sum(d);
    float r, da;
    if constexpr (Back) {
        r = rms[row];
        da = (-.5f * cast(d)) * (r * r * r) * (1.f / D);
    } else {
        r = rsqrtf(__fmul_rn(d, 1.f / D) + eps);
        if (!lane)
            rms[row] = r;
    }
    float z = cast(r);
#pragma unroll
    for (int i = 0; i < K; ++i) {
        Block<V> y;
        Block<V> extra;
        if constexpr (Back)
            if (skip)
                extra = reinterpret_cast<const Block<V> *>(skip)[start + i * 32];
#pragma unroll
        for (int j = 0; j < V; ++j) {
            float v = from_b(src[i].a[j]);
            float t;
            if constexpr (Back) {
                // The skip path reaches h before the two contributions
                // from h * rsqrt(...). Preserve both bf16 additions.
                float direct = cast(from_b(g[i].a[j]) * z);
                if (skip)
                    direct = cast(direct + from_b(extra.a[j]));
                t = cast(da * (2.f * v)) + direct;
            } else
                t = v * z;
            y.a[j] = to_b(t);
        }
        reinterpret_cast<Block<V> *>(out)[start + i * 32] = y;
    }
}
template <bool Back>
__global__ void swiglu(const b *__restrict__ x, const b *__restrict__ dy, b *__restrict__ out, int n) {
    constexpr int H = 2560, V = 8;
    int i = (blockIdx.x * blockDim.x + threadIdx.x);
    if (i * V >= n * H)
        return;
    int j = i + (i / (H / V)) * (H / V);
    Block<V> a = reinterpret_cast<const Block<V> *>(x)[j], b1 = reinterpret_cast<const Block<V> *>(x)[j + H / V];
    Block<V> grad, y, u;
    if constexpr (Back)
        grad = reinterpret_cast<const Block<V> *>(dy)[i];
#pragma unroll
    for (int k = 0; k < V; ++k) {
        float g = from_b(a.a[k]);
        float t = from_b(b1.a[k]);
        float s = 1.f / (1.f + expf(-g));
        float f = cast(g / (1.f + expf(-g)));
        if constexpr (Back) {
            float z = from_b(grad.a[k]);
            y.a[k] = to_b(cast(z * t) * s * (1.f + g * (1.f - s)));
            u.a[k] = to_b(z * f);
        } else
            y.a[k] = to_b(f * t);
    }
    if constexpr (Back) {
        reinterpret_cast<Block<V> *>(out)[j] = y;
        reinterpret_cast<Block<V> *>(out)[j + H / V] = u;
    } else
        reinterpret_cast<Block<V> *>(out)[i] = y;
}
} // namespace head

extern "C" int head_rms(const head::b *x, const head::b *dy, head::b *y, float *r, int n, float eps,
                        const head::b *skip, cudaStream_t st) {
    int grid = (n + 3) / 4;
    if (dy)
        head::rms<4, true><<<grid, 128, 0, st>>>(x, dy, y, r, eps, n, skip);
    else
        head::rms<4, false><<<grid, 128, 0, st>>>(x, dy, y, r, eps, n, nullptr);
    return cudaGetLastError();
}
extern "C" int head_act(const head::b *x, const head::b *dy, head::b *y, int n, cudaStream_t st) {
    const int grid = (n * 320 + 255) / 256;
    if (dy)
        head::swiglu<true><<<grid, 256, 0, st>>>(x, dy, y, n);
    else
        head::swiglu<false><<<grid, 256, 0, st>>>(x, dy, y, n);
    return cudaGetLastError();
}

namespace series {
template <int N> __global__ void batch(const uint4 *__restrict__ x, uint4 *__restrict__ out, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride)
        return;
    uint4 v[N];
#pragma unroll
    for (int j = 0; j < N; ++j)
        v[j] = x[i + stride * j];
    uint4 sum = v[0];
#pragma unroll
    for (int j = 1; j < N; ++j) {
        auto add = [](unsigned a, unsigned b) {
            unsigned z;
            asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(z) : "r"(a), "r"(b));
            return z;
        };
        sum = make_uint4(add(sum.x, v[j].x), add(sum.y, v[j].y), add(sum.z, v[j].z), add(sum.w, v[j].w));
    }
    out[i] = sum;
}
} // namespace series
extern "C" int series_sum(const uint4 *x, uint4 *out, int count, int stride, cudaStream_t stream) {
    int grid = (stride + 255) / 256;
#define RUN(n)                                                                                                         \
    case n:                                                                                                            \
        series::batch<n><<<grid, 256, 0, stream>>>(x, out, stride);                                                    \
        break
    switch (count) {
        RUN(2);
        RUN(4);
        RUN(6);
        RUN(8);
    default:
        return -1;
    }
    return cudaGetLastError();
}
#undef RUN
