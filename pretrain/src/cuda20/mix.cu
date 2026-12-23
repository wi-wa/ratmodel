#include <type_traits>
// 20-layer depth mixing. Five 256-element tiles of a row, matching the
// reference CUDA reduction order. Specialise the always-unnormalised values.
// Read the old gradients separately and early to avoid alias serialisation.
#include <cuda_runtime.h>
#include <cstdint>
namespace mixer {
using bf = unsigned short;
struct Slots {
    long long s[20];
};
struct Raw {
    uint4 r;
    __device__ __forceinline__ float get(int i) const {
        unsigned x = i < 4 ? (i < 2 ? r.x : r.y) : (i < 6 ? r.z : r.w);
        return __uint_as_float(i & 1 ? x & 0xffff0000u : x << 16);
    }
};
__device__ __forceinline__ unsigned pack(float x, float y) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(y), "f"(x));
    return p;
}
__device__ __forceinline__ void store(bf *p, float *x) {
    *reinterpret_cast<uint4 *>(p) = make_uint4(pack(x[0], x[1]), pack(x[2], x[3]), pack(x[4], x[5]), pack(x[6], x[7]));
}
__device__ __forceinline__ float row_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}
using u64 = unsigned long long;
using ui = unsigned int;
__device__ __forceinline__ ui sm(const void *ptr) { return (ui)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void init(ui ptr, ui count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(ptr), "r"(count) : "memory");
}
__device__ __forceinline__ void wait(ui ptr, int parity) {
    asm volatile(
        "{ .reg .pred q; AGAIN: mbarrier.try_wait.parity.shared::cta.b64 q,[%0],%1; @!q bra AGAIN; }" ::"r"(ptr),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void arrive(ui ptr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(ptr) : "memory");
}
__device__ __forceinline__ void barrier_init_done() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// One extra warp fills the next two or three entire rows. A row becomes
// reusable after a barrier joins all five readers and lane zero signals the producer.
// Use a named 160-thread barrier in the consumer math, excluding the loader.
template <int R, int ST> struct alignas(128) Shelf {
    uint4 tile[ST][R][160];
    u64 full[ST], released[ST];
};
__device__ __forceinline__ void bulk(ui dest, const bf *src, ui bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2560;" ::"r"(bar) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],2560,[%2];" ::"r"(dest),
                 "l"(src), "r"(bar)
                 : "memory");
}
template <int S, int G, bool BACK, int ST>
__device__ __forceinline__ bool loadrows(Shelf<S + G + int(BACK), ST> &x, const bf *src, Slots sl, const bf *du,
                                         const bf *grad, long long stride, int first, int count) {
    const int t = threadIdx.x, lane = t % 32;
    const int total = S + (BACK ? 1 : 0) + (grad ? G : 0);
    if (t < ST) {
        init(sm(x.full + t), total);
        init(sm(x.released + t), 1);
        barrier_init_done();
    }
    __syncthreads();
    if (t < 160)
        return false;
    if (lane >= total)
        return true;
    const bf *p = lane < S ? src + sl.s[lane] * stride : (lane == S ? du : grad + (lane - S - 1) * stride);
    p += first * 1280;
    for (int i = 0; i < count; ++i) {
        int q = i % ST;
        if (i >= ST)
            wait(sm(x.released + q), (i / ST - 1) & 1);
        bulk(sm(x.tile[q][lane]), p + i * 1280, sm(x.full + q));
    }
    return true;
}
__device__ __forceinline__ void sync160() { asm volatile("bar.sync 1,160;" ::: "memory"); }
template <int S, int ST>

__global__ void __launch_bounds__(192, 2)
    front(const bf *__restrict__ src, Slots sl, const float *__restrict__ wg, const float *__restrict__ gain,
          bf *__restrict__ out, float *__restrict__ alpha, float *__restrict__ rs, float *__restrict__ lg,
          float *__restrict__ rh, int N, int rpb, float eps, const float *__restrict__ prior) {
    __shared__ float sums[5], dot[5][S], norm[5];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int col = threadIdx.x * 8;
    const long long stride = (long long)N * 1280;
    const int start = blockIdx.x * rpb;
    constexpr float inv = 1.f / 1280;
    extern __shared__ __align__(128) unsigned char raw[];
    auto &mem = *reinterpret_cast<Shelf<S, ST> *>(raw);
    if (loadrows<S, 0, false, ST>(mem, src, sl, nullptr, nullptr, stride, start, rpb))
        return;
    float wv[8], gn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wv[i] = wg[col + i];
        gn[i] = gain[col + i];
    }
    for (int row = start; row < start + rpb; ++row) {
        const int off = row * 1280 + col;
        Raw src_r[S];
        // Every source except the final one is a completed block. Its RMS
        // is exactly the value calculated by the first sublayer that saw it.
        float cached = 0.f;
        if constexpr (S > 1)
            cached = prior[row * 20 + (lane < S - 1 ? lane : 0)];
        int j0 = (row - start) % ST;
        wait(sm(mem.full + j0), ((row - start) / ST) & 1);
#pragma unroll
        for (int i = 0; i < S; ++i)
            src_r[i].r = mem.tile[j0][i][threadIdx.x];
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        sync160();
        if (!threadIdx.x)
            arrive(sm(mem.released + j0));
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float ss = 0.f, dt = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float x = src_r[i].get(k);
                if (i == S - 1)
                    ss += x * x;
                dt += x * wv[k];
            }
            if (i == S - 1)
                ss = row_sum(ss);
            dt = row_sum(dt);
            if (lane == 0) {
                if (i == S - 1)
                    sums[w] = ss;
                dot[w][i] = dt;
            }
        }
        sync160();

        const int is = lane < S ? lane : 0;
        float rs0 = 0.f, lg0 = 0.f;
        {
            float r = 0.f, q = 0.f;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                r += sums[j];
                q += dot[j][is];
            }
            rs0 = is == S - 1 ? rsqrtf(r * inv + eps) : cached;
            lg0 = q * rs0;
        }
        float h[8] = {}, al = 0.f;
        {
            float top = lg0;
#pragma unroll
            for (int j = 8; j; j /= 2)
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, j, 16));
            float x = __expf(lg0 - top);
            float tot = 0;
#pragma unroll
            for (int i = 0; i < S; ++i)
                tot += __shfl_sync(0xffffffffu, x, i);
            al = x * (1.f / tot);
#pragma unroll
            for (int i = 0; i < S; ++i) {
                float y = __shfl_sync(0xffffffffu, al, i);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    h[k] += y * src_r[i].get(k);
            }
        }
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            q += h[k] * h[k];
        q = row_sum(q);
        if (!lane)
            norm[w] = q;
        sync160();
        float v = 0;
#pragma unroll
        for (int j = 0; j < 5; ++j)
            v += norm[j];
        float r = rsqrtf(v * inv + eps);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            h[k] *= r * gn[k];
        store(out + off, h);
        if (threadIdx.x < S) {
            alpha[row * 20 + lane] = al;
            rs[row * 20 + lane] = rs0;
            lg[row * 20 + lane] = lg0;
        }
        if (!threadIdx.x)
            rh[row] = r;
    }
}

// Differentiate each sublayer as soon as its residual is needed. DELAY
// postpones writes to completed block outputs until all eight queries
// have run, keeping the same order and intermediate bf16 roundings.
template <int S, bool DELAY, int ST>
__global__ void __launch_bounds__(192, 2)
    local(const bf *__restrict__ src, Slots sl, bf *__restrict__ grad, const bf *__restrict__ du,
          const float *__restrict__ wg, const float *__restrict__ gain, const float *__restrict__ alpha,
          const float *__restrict__ rs, const float *__restrict__ lg, const float *__restrict__ rh,
          float *__restrict__ pg, float *__restrict__ pw, float *__restrict__ DH, float *__restrict__ coef, int N,
          int rpb) {
    __shared__ float sums[5][S], norm[5];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int col = threadIdx.x * 8;
    const long long stride = (long long)N * 1280;
    const int start = blockIdx.x * rpb;
    constexpr float inv = 1.f / 1280;
    constexpr int G = DELAY ? 1 : S;
    extern __shared__ __align__(128) unsigned char raw[];
    auto &mem = *reinterpret_cast<Shelf<S + 1 + G, ST> *>(raw);
    if (loadrows<S, G, true, ST>(mem, src, sl, du, grad, stride, start, rpb))
        return;
    float wv[8], gn[8], dg[8] = {}, dw[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wv[i] = wg[col + i];
        gn[i] = gain[col + i];
    }
    __shared__ __align__(16) float stats[16][64];
    {
        if (threadIdx.x < 80) {
#pragma unroll
            for (int x = 0; x < 3; ++x) {
                const float *a = x == 0 ? alpha : (x == 1 ? rs : lg);
                int t = threadIdx.x;
                *reinterpret_cast<float4 *>(&stats[t / 5][20 * x + (t % 5) * 4]) =
                    reinterpret_cast<const float4 *>(a + start * 20)[t];
            }
        }
        if (threadIdx.x < 16)
            stats[threadIdx.x][60] = rh[start + threadIdx.x];
        sync160();
    }
    for (int row = start; row < start + rpb; ++row) {
        const int off = row * 1280 + col;
        Raw src_r[S], gr[G], du_r;
        float a[S], h[8] = {}, dh[8];
        auto lds = [&](int id, int x) { return stats[row - start][id * 20 + x]; };
        int is = lane < S ? lane : 0;
        float rs0 = lds(1, is), logit0 = lds(2, is), al = lds(0, is);
        float r = stats[row - start][60];
        int j0 = (row - start) % ST;
        wait(sm(mem.full + j0), ((row - start) / ST) & 1);
        auto &saved = mem.tile[j0];
#pragma unroll
        for (int i = 0; i < S; i++)
            src_r[i].r = saved[i][threadIdx.x];
        du_r.r = saved[S][threadIdx.x];
#pragma unroll
        for (int i = 0; i < G; ++i)
            if (!DELAY || grad)
                gr[i].r = saved[S + 1 + i][threadIdx.x];
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        sync160();
        if (!threadIdx.x)
            arrive(sm(mem.released + j0));
#pragma unroll
        for (int i = 0; i < S; ++i) {
            a[i] = __shfl_sync(0xffffffffu, al, i);

#pragma unroll
            for (int k = 0; k < 8; ++k)
                h[k] += a[i] * src_r[i].get(k);
        }
        float t = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float u = du_r.get(i);
            h[i] *= r;
            dg[i] += u * h[i];
            dh[i] = u * gn[i];
            t += dh[i] * h[i];
        }
        t = row_sum(t);
        if (!lane)
            norm[w] = t;
        sync160();
        t = 0;
#pragma unroll
        for (int i = 0; i < 5; ++i)
            t += norm[i];
        t *= inv;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            dh[i] = (dh[i] - h[i] * t) * r;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float tmp = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                tmp += src_r[i].get(k) * dh[k];
            tmp = row_sum(tmp);
            if (!lane)
                sums[w][i] = tmp;
        }
        sync160();

        float sda = 0, x0 = 0;
#pragma unroll
        for (int j = 0; j < 5; ++j)
            x0 += sums[j][is];
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float x = __shfl_sync(0xffffffffu, x0, i);
            // Match the reference compiler's contraction at six or more sources.
            if constexpr (S < 6)
                sda += __fmul_rn(a[i], x);
            else
                sda += a[i] * x;
        }
        float dl0 = al * (x0 - sda);
        float c0 = dl0 * rs0, e0 = dl0 * logit0 * rs0 * rs0 * inv;
        // The first warp already has one source per lane. Store all
        // coefficients before broadcasting each one across the row.
        if (DELAY && threadIdx.x < S) {
            coef[row * 60 + lane] = al;
            coef[row * 60 + 20 + lane] = c0;
            coef[row * 60 + 40 + lane] = e0;
        }
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float c = __shfl_sync(0xffffffffu, c0, i);
            float e = __shfl_sync(0xffffffffu, e0, i);
            float z[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = src_r[i].get(k);
                dw[k] += c * v;
                if (!DELAY || (i == S - 1 && grad))
                    z[k] = gr[DELAY ? 0 : i].get(k) + a[i] * dh[k] + c * wv[k] - e * v;
            }
            if (!DELAY || (i == S - 1 && grad))
                store(grad + (DELAY ? 0 : i) * stride + off, z);
        }
        if constexpr (DELAY)
#pragma unroll
            for (int j = 0; j < 2; ++j)
                *reinterpret_cast<float4 *>(DH + off + 4 * j) =
                    make_float4(dh[4 * j], dh[4 * j + 1], dh[4 * j + 2], dh[4 * j + 3]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4 *>(pg + blockIdx.x * 1280 + col + j * 4) =
            make_float4(dg[j * 4], dg[j * 4 + 1], dg[j * 4 + 2], dg[j * 4 + 3]);
        *reinterpret_cast<float4 *>(pw + blockIdx.x * 1280 + col + j * 4) =
            make_float4(dw[j * 4], dw[j * 4 + 1], dw[j * 4 + 2], dw[j * 4 + 3]);
    }
}

template <int S, int ST>
int forward(const bf *src, Slots sl, const float *wg, const float *gain, bf *out, float *alpha, float *rs, float *lg,
            float *rh, int N, int rpb, float eps, const float *prior, cudaStream_t st) {
    constexpr int mem = sizeof(Shelf<S, ST>);
    static auto ec = cudaFuncSetAttribute(front<S, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem);
    if (ec)
        return ec;
    front<S, ST><<<N / rpb, 192, mem, st>>>(src, sl, wg, gain, out, alpha, rs, lg, rh, N, rpb, eps, prior);
    return cudaGetLastError();
}
template <int S, bool Delay, int ST>
int backward(const bf *src, Slots sl, bf *gp, const bf *du, const float *wg, const float *gain, const float *alpha,
             const float *rs, const float *lg, const float *rh, float *pg, float *pw, float *dh, float *coef, int N,
             cudaStream_t st) {
    constexpr int mem = sizeof(Shelf<S + (Delay ? 1 : S) + 1, ST>);
    static auto ec = cudaFuncSetAttribute(local<S, Delay, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, mem);
    if (ec)
        return ec;
    local<S, Delay, ST>
        <<<N / 16, 192, mem, st>>>(src, sl, gp, du, wg, gain, alpha, rs, lg, rh, pg, pw, dh, coef, N, 16);
    return cudaGetLastError();
}
// This kernel consumes the saved fp32 derivatives and coefficients.
// Every iteration reproduces one original update to the bf16 gradient.
template <int S, int COLS>
__global__ void __launch_bounds__(160, 2)
    push(const bf *__restrict__ src, bf *__restrict__ grad, const float *__restrict__ query,
         const float *__restrict__ DH, const float *__restrict__ coef, int N, int reverse) {
    __shared__ float a[8][3][S];
    int row = blockIdx.x / (8 / COLS), col = COLS * threadIdx.x + (blockIdx.x % (8 / COLS)) * 160 * COLS;
    int off = row * 1280 + col;
    const long long stride = (long long)N * 1280;
    int u = threadIdx.x / 20, v = threadIdx.x % 20;
    if (v < S) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            a[u][j][v] = coef[(u * N + row) * 60 + 20 * j + v];
    }
    using Pair = typename std::conditional<COLS == 4, uint2, unsigned>::type;
    using Dv = typename std::conditional<COLS == 4, float4, float2>::type;
    Pair s[S], g[S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
        s[i] = *reinterpret_cast<const Pair *>(src + (reverse ? 10 - i : i) * stride + off);
        g[i] = *reinterpret_cast<const Pair *>(grad + i * stride + off);
    }
    Dv h[8], w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        h[j] = *reinterpret_cast<const Dv *>(DH + stride * j + off);
        w[j] = *reinterpret_cast<const Dv *>(query + j * 1280 + col);
    }
    __syncthreads();
    auto half = [&](Pair x, int j) {
        unsigned d;
        if constexpr (COLS == 4)
            d = j < 2 ? x.x : x.y;
        else
            d = x;
        return __uint_as_float(j % 2 ? d & 0xffff0000u : d << 16);
    };
#pragma unroll
    for (int j = 7; j >= 0; --j) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float z[COLS];
#pragma unroll
            for (int k = 0; k < COLS; ++k) {
                float dh, q;
                if constexpr (COLS == 4) {
                    dh = k < 2 ? (k ? h[j].y : h[j].x) : (k == 2 ? h[j].z : h[j].w);
                    q = k < 2 ? (k ? w[j].y : w[j].x) : (k == 2 ? w[j].z : w[j].w);
                } else {
                    dh = k ? h[j].y : h[j].x;
                    q = k ? w[j].y : w[j].x;
                }
                z[k] = half(g[i], k) + a[j][0][i] * dh + a[j][1][i] * q - a[j][2][i] * half(s[i], k);
            }
            if constexpr (COLS == 4)
                g[i] = make_uint2(pack(z[0], z[1]), pack(z[2], z[3]));
            else
                g[i] = pack(z[0], z[1]);
        }
    }
#pragma unroll
    for (int i = 0; i < S; ++i)
        *reinterpret_cast<Pair *>(grad + i * stride + off) = g[i];
}
} // namespace mixer
extern "C" int mixfront(const mixer::bf *src, const long long *slots, const float *wg, const float *gain,
                        mixer::bf *out, float *alpha, float *rs, float *lg, float *rh, int N, int S, int rpb, float eps,
                        const float *prior, cudaStream_t stream) {
    if (rpb != 16 || S < 1 || S > 11 || N % rpb)
        return -2;
    mixer::Slots sl{};
    for (int i = 0; i < S; ++i)
        sl.s[i] = slots[i];

#define FRONT(k)                                                                                                       \
    case k:                                                                                                            \
        return mixer::forward<k, 2>(src, sl, wg, gain, out, alpha, rs, lg, rh, N, rpb, eps, prior, stream)
    switch (S) {
        FRONT(1);
        FRONT(2);
        FRONT(3);
        FRONT(4);
        FRONT(5);
        FRONT(6);
        FRONT(7);
        FRONT(8);
        FRONT(9);
        FRONT(10);
        FRONT(11);
    default:
        return -1;
    }
#undef FRONT
    return cudaGetLastError();
}
extern "C" int gm(const mixer::bf *src, const long long *slots, mixer::bf *gp, const mixer::bf *du, const float *wg,
                  const float *gain, const float *alpha, const float *rs, const float *lg, const float *rh, float *pg,
                  float *pw, float *dh, float *coef, int N, int S, int depth, cudaStream_t st) {
    mixer::Slots sl{};
    if (S < 1 || S > 11 || N % 16 || (dh && depth < 4))
        return -1;
    for (int i = 0; i < S; ++i)
        sl.s[i] = slots[i];
#define BWD(k, delayed)                                                                                                \
    case k:                                                                                                            \
        return mixer::backward<k, delayed, (k >= 9 ? 3 : 2)>(src, sl, gp, du, wg, gain, alpha, rs, lg, rh, pg, pw, dh, \
                                                             coef, N, st)
    if (!dh) {
        switch (S) {
            BWD(1, false);
            BWD(2, false);
            BWD(3, false);
            BWD(4, false);
        default:
            return -1;
        }
    } else {
        switch (S) {
            BWD(4, true);
            BWD(5, true);
            BWD(6, true);
            BWD(7, true);
            BWD(8, true);
            BWD(9, true);
            BWD(10, true);
            BWD(11, true);
        default:
            return -2;
        }
    }
#undef BWD
}

extern "C" int mixpush(const mixer::bf *src, mixer::bf *g, const float *query, const float *dh, const float *coef,
                       int N, int S, int rev, cudaStream_t st) {
#define PUSH(k)                                                                                                        \
    case k:                                                                                                            \
        mixer::push<k, 4><<<N * 2, 160, 0, st>>>(src, g, query, dh, coef, N, rev);                                     \
        break
    switch (S) {
        PUSH(4);
        PUSH(5);
        PUSH(6);
        PUSH(7);
        PUSH(8);
        PUSH(9);
        PUSH(10);
    default:
        return -2;
    }
#undef PUSH
    return cudaGetLastError();
}
