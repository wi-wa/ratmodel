// Same four-tap convolution, unit norm, sigmoid, decay and rounding as
// cuda/kda.cu. Compute Q and K together, sharing their running log decay.
// Only training on whole rows is selected here. Document-boundary variants
// use the original path.
#include "kda.cuh"
namespace kda {
constexpr int TAPS = 4; // taps of the filters

template <int G> __device__ __forceinline__ float head_sum(float x) { // over the G lanes of a head
#pragma unroll
    for (int o = G >> 1; o > 0; o >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
template <int VEC> __device__ __forceinline__ void load_blkf(const bf16 *__restrict__ p, float *v) { // VEC bf16
    unsigned int raw[VEC / 2];
    if (VEC == 8) {
        const uint4 x = *reinterpret_cast<const uint4 *>(p);
        raw[0] = x.x;
        raw[1] = x.y;
        raw[2] = x.z;
        raw[3] = x.w;
    } else if (VEC == 4) {
        const uint2 x = *reinterpret_cast<const uint2 *>(p);
        raw[0] = x.x;
        raw[1] = x.y;
    } else
        raw[0] = *reinterpret_cast<const unsigned int *>(p);
#pragma unroll
    for (int j = 0; j < VEC / 2; ++j) {
        v[2 * j] = __uint_as_float(raw[j] << 16);
        v[2 * j + 1] = __uint_as_float(raw[j] & 0xffff0000u);
    }
}
// the same, or zeros (a row before a sequence's first or after its last)
template <int VEC> __device__ __forceinline__ void load_blkz(const bf16 *__restrict__ p, bool there, float *v) {
    if (there)
        load_blkf<VEC>(p, v);
    else {
#pragma unroll
        for (int j = 0; j < VEC; ++j)
            v[j] = 0.f;
    }
}
template <int VEC> __device__ __forceinline__ void store_blk(bf16 *__restrict__ p, const float *v) {
    unsigned int w[VEC / 2];
#pragma unroll
    for (int j = 0; j < VEC / 2; ++j)
        w[j] = pack(v[2 * j], v[2 * j + 1]);
    if (VEC == 8) {
        uint4 x;
        x.x = w[0];
        x.y = w[1];
        x.z = w[2];
        x.w = w[3];
        *reinterpret_cast<uint4 *>(p) = x;
    } else if (VEC == 4) {
        uint2 x;
        x.x = w[0];
        x.y = w[1];
        *reinterpret_cast<uint2 *>(p) = x;
    } else
        *reinterpret_cast<unsigned int *>(p) = w[0];
}
template <int VEC> __device__ __forceinline__ void load_f32(const float *__restrict__ p, float *v) {
    if (VEC == 2) {
        const float2 x = *reinterpret_cast<const float2 *>(p);
        v[0] = x.x;
        v[1] = x.y;
        return;
    }
#pragma unroll
    for (int j = 0; j < VEC; j += 4) {
        const float4 x = *reinterpret_cast<const float4 *>(p + j);
        v[j] = x.x;
        v[j + 1] = x.y;
        v[j + 2] = x.z;
        v[j + 3] = x.w;
    }
}
template <int VEC> __device__ __forceinline__ void store_f32(float *__restrict__ p, const float *v) {
    if (VEC == 2) {
        *reinterpret_cast<float2 *>(p) = make_float2(v[0], v[1]);
        return;
    }
#pragma unroll
    for (int j = 0; j < VEC; j += 4)
        *reinterpret_cast<float4 *>(p + j) = make_float4(v[j], v[j + 1], v[j + 2], v[j + 3]);
}
// the four taps of VEC filters (taps [columns][4]) as tp[tap][column]
template <int VEC> __device__ __forceinline__ void load_taps(const float *__restrict__ p, float tp[TAPS][VEC]) {
#pragma unroll
    for (int c = 0; c < VEC; ++c) {
        const float4 x = *reinterpret_cast<const float4 *>(p + c * TAPS);
        tp[0][c] = x.x;
        tp[1][c] = x.y;
        tp[2][c] = x.z;
        tp[3][c] = x.w;
    }
}
// 2^x, 1 / x and log2(x) as the GPU's one instruction each (expf() and a division are several around these)
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float lg2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float sigm(float x) { return rcp(1.f + ex2(-LOG2E * x)); }
__device__ __forceinline__ float ld_round(float x) {
    return __uint_as_float((__float_as_uint(x) + 0x8000u) & 0xffff0000u);
} // x as bf16 holds it

// M = (1 + beta A)^-1 beta, column `lane` in mm (lanes 0..15): M[i][j] = beta_i ((i == j) - sum_{l<i} A[i][l] M[l][j]).
// A[i][l] = (kt_l . kb_i) is cc[i / 8][(i & 1) + 2 (l / 8)] of lane 4 (l % 8) + (i % 8) / 2; rb: lane i holds beta_i.
__device__ __forceinline__ void substitution(float mm[C], const float cc[4][4], float rb, int lane) {
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float acc = i == lane ? 1.f : 0.f;
#pragma unroll
        for (int l = 0; l < i; ++l)
            acc -= __shfl_sync(0xffffffffu, cc[i >> 3][(i & 1) + 2 * (l >> 3)], 4 * (l & 7) + ((i & 7) >> 1)) * mm[l];
        const float bi =
            __shfl_sync(0xffffffffu, rb, i); // (every lane must take part in a shuffle: not inside the choice below)
        mm[i] = i < lane ? 0.f : bi * acc;
    }
}
__device__ __forceinline__ void unpack4(uint2 v, float *x) {
    x[0] = __uint_as_float(v.x << 16);
    x[1] = __uint_as_float(v.x & 0xffff0000u);
    x[2] = __uint_as_float(v.y << 16);
    x[3] = __uint_as_float(v.y & 0xffff0000u);
}

// A warp's Q and K columns share the same log decay, so carry one copy
// of that running sum. Optionally form M and Aq without an extra read.
template <bool MAT, int UNR>
__global__ void joint_k(const bf16 *__restrict__ P, const bf16 *__restrict__ F, const bf16 *__restrict__ BL,
                        const float *__restrict__ taps, const float *__restrict__ ealog, const float *__restrict__ dt,
                        bf16 *__restrict__ QB, bf16 *__restrict__ KB, bf16 *__restrict__ KT, float *__restrict__ GAMC,
                        float *__restrict__ BETA, float *__restrict__ RQ, float *__restrict__ RK,
                        bf16 *__restrict__ mats, int N, int T, int blw, float floor, float eps) {
    constexpr int D = 128, d = 1280, Hd = 10, SP = 3 * d;
    __shared__ __align__(16) bf16 sm[MAT ? 2 : 1][MAT ? 3 * 16 * D : 1];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int widx = (blockIdx.x * (blockDim.x / 32)) + warp, head = blockIdx.y;
    const int row0 = widx * 16;
    if (row0 >= N)
        return;
    int i0 = head * D + 4 * lane;
    float ktaps[4][4], qtaps[4][4], qq[4][4], kk[4][4];
    bool before = row0 % T != 0;
    load_taps<4>(taps + i0 * 4, qtaps);
    load_taps<4>(taps + (d + i0) * 4, ktaps);
    const bf16 *ptr = P + row0 * SP + i0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        load_blkz<4>(ptr + (j - 3) * SP, before, qq[j]);
        load_blkz<4>(ptr + (j - 3) * SP + d, before, kk[j]);
    }
    float depth[4], gam[4] = {}, de[4];
    load_f32<4>(dt + i0, depth);
    float rb = 0;
    if (lane < 16) {
        rb = sigm(ld(BL + (row0 + lane) * blw + 256 + head));
        BETA[(row0 + lane) * Hd + head] = rb;
    }
    float ea = ealog[head], fl2 = floor * LOG2E;
    // The replay has no triangular solve and can keep a deeper queue.
    // Preload packed rows while evaluating the previous causal filter.
    // Clamp the unused tail reads to the last valid row in this chunk.
    constexpr int AHEAD = MAT ? 2 : 4;
    uint2 qrow[AHEAD], krow[AHEAD], frow[AHEAD];
    auto fetch = [&](int slot, int r) {
        qrow[slot] = *reinterpret_cast<const uint2 *>(ptr + r * SP);
        krow[slot] = *reinterpret_cast<const uint2 *>(ptr + r * SP + d);
        frow[slot] = *reinterpret_cast<const uint2 *>(F + (row0 + r) * d + i0);
    };
#pragma unroll
    for (int i = 0; i < AHEAD; ++i)
        fetch(i, i);
#pragma unroll UNR
    for (int r = 0; r < 16; ++r) {
        float f[4], q[4], k[4], t[4], qs = 0, ks = 0;
        int off = (row0 + r) * d + i0;
        uint2 pq = qrow[0], pk = krow[0], pf = frow[0];
#pragma unroll
        for (int i = 0; i + 1 < AHEAD; ++i) {
            qrow[i] = qrow[i + 1];
            krow[i] = krow[i + 1];
            frow[i] = frow[i + 1];
        }
        fetch(AHEAD - 1, min(15, r + AHEAD));
        unpack4(pq, qq[3]);
        unpack4(pk, kk[3]);
        unpack4(pf, f);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a = qtaps[0][c] * qq[0][c] + qtaps[1][c] * qq[1][c] + qtaps[2][c] * qq[2][c] + qtaps[3][c] * qq[3][c];
            float b = ktaps[0][c] * kk[0][c] + ktaps[1][c] * kk[1][c] + ktaps[2][c] * kk[2][c] + ktaps[3][c] * kk[3][c];
            q[c] = a * sigm(a);
            k[c] = b * sigm(b);
            qs += q[c] * q[c];
            ks += k[c] * k[c];
            gam[c] += fl2 * sigm(ea * (f[c] + depth[c]));
            de[c] = ex2(gam[c]);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                qq[j][c] = qq[j + 1][c];
                kk[j][c] = kk[j + 1][c];
            }
        }
        float rq = rsqrtf(head_sum<32>(qs) + eps), rk = rsqrtf(head_sum<32>(ks) + eps);
        if (lane == 0 && (!MAT || RQ)) {
            RQ[(row0 + r) * Hd + head] = rq;
            RK[(row0 + r) * Hd + head] = rk;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            q[c] = ld_round(q[c] * rq) * de[c];
            float x = ld_round(k[c] * rk);
            k[c] = x * de[c];
            t[c] = x * rcp(de[c]);
        }
        store_blk<4>(QB + off, q);
        store_blk<4>(KB + off, k);
        store_blk<4>(KT + off, t);
        if constexpr (MAT) {
            bf16 *dst = sm[warp] + seg::offset(r, lane / 2) + (lane % 2) * 4;
            store_blk<4>(dst, q);
            store_blk<4>(dst + 2048, k);
            store_blk<4>(dst + 4096, t);
        }
    }
    store_f32<4>(GAMC + widx * d + i0, de);
    if constexpr (MAT) {
        __syncwarp();
        float cc[4][4] = {}, mm[C];
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            unsigned ad[4], ka[4], qa[4];
            seg::tile<false>(ad, sm[warp] + 4096, x, lane);
            seg::tile<false>(ka, sm[warp] + 2048, x, lane);
            seg::tile<false>(qa, sm[warp], x, lane);
            unsigned a[4] = {ad[0], ad[2], ad[1], ad[3]};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                mma(cc[j], a, ka[2 * j], ka[2 * j + 1]);
                mma(cc[2 + j], a, qa[2 * j], qa[2 * j + 1]);
            }
        }
        __syncwarp();
        int g = lane / 4, t = lane % 4;
        bf16 *out = sm[warp];
#pragma unroll
        for (int n = 2; n < 4; ++n)
            for (int i = 0; i < 4; ++i) {
                int j = g + 8 * (i / 2), r = (n - 2) * 8 + 2 * t + (i & 1);
                out[r * 16 + j] = j <= r ? bfr(cc[n][i]) : 0;
            }
        substitution(mm, cc, rb, lane);
        if (lane < 16) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                out[256 + i * 16 + lane] = bfr(mm[i]);
        }
        __syncwarp();
        int item = ((row0 / T) * Hd + head) * (T / 16) + (row0 % T) / 16;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<uint4 *>(mats + item * 512 + i * 256 + lane * 8) =
                *reinterpret_cast<uint4 *>(out + i * 256 + lane * 8);
    }
}
template <int V>
__global__ void v_k(const bf16 *__restrict__ P, const float *__restrict__ taps, bf16 *__restrict__ out, int N, int T) {
    constexpr int d = 1280, sp = 3 * d;
    int lane = threadIdx.x % 32, row0 = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * 16;
    if (row0 >= N)
        return;
    int i0 = blockIdx.y * 32 * V + lane * V;
    const bf16 *p = P + row0 * sp + 2 * d + i0;
    float t[4][V], w[4][V];
    load_taps<V>(taps + (2 * d + i0) * 4, t);
    bool before = row0 % T != 0;
#pragma unroll
    for (int j = 0; j < 3; ++j)
        load_blkz<V>(p + (j - 3) * sp, before, w[j]);
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
        load_blkf<V>(p + r * sp, w[3]);
        float y[V];
#pragma unroll
        for (int c = 0; c < V; ++c) {
            float a = t[0][c] * w[0][c] + t[1][c] * w[1][c] + t[2][c] * w[2][c] + t[3][c] * w[3][c];
            y[c] = a * sigm(a);
#pragma unroll
            for (int j = 0; j < 3; ++j)
                w[j][c] = w[j + 1][c];
        }
        store_blk<V>(out + (row0 + r) * d + i0, y);
    }
}

// Differentiate the convolution in the same warp that handles normalization.
// Only the three boundary rows need contributions from a neighboring chunk.
// Stage those rather than storing and reading a full intermediate tensor.
template <int PER, int D, int VEC, bool Value, int UNR, int Occupancy>
__global__ void __launch_bounds__(64, Occupancy)
    prep_bwd_k(const bf16 *__restrict__ P, const bf16 *__restrict__ F, const float *__restrict__ RQ,
               const float *__restrict__ RK, const float *__restrict__ BETA, const float *__restrict__ GAMC,
               const bf16 *__restrict__ dQB, const bf16 *__restrict__ dKB, const bf16 *__restrict__ dKT,
               const bf16 *__restrict__ dV, const float *__restrict__ HC, const float *__restrict__ dBETA,
               const float *__restrict__ taps, const float *__restrict__ ealog, const float *__restrict__ dt,
               bf16 *__restrict__ DY, bf16 *__restrict__ DF, float *__restrict__ DBL, float *__restrict__ ptaps,
               float *__restrict__ pdt, float *__restrict__ palog, bf16 *__restrict__ top, int N, int T, float floor) {
    constexpr int d = PER * 32, GL = D / VEC, Hd = d / D, SP = 3 * d;
    const int lane = threadIdx.x & 31;
    const int widx = (int)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = widx * C;
    if (row0 >= N)
        return;
    const bool before = row0 % T != 0;
    const float fl2 = floor * LOG2E;
    __shared__ __align__(16) bf16 cache[2 * 16 * 128];
    // Q traverses each tile in time order. K needs the same F in reverse.
    __shared__ __align__(16) bf16 saved[2 * 16 * 128];
    bf16 *portion = saved + threadIdx.x / 32 * (16 * 128) + lane * 4;
    bf16 *partial = cache + threadIdx.x / 32 * (16 * 128) + lane * 4;
    {
        const int b = blockIdx.y;
        const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
        const float ea = ealog[head];
        // Distribute the sixteen inverse norms across the low lanes.
        float qr = 0, kr = 0;
        if (!Value && lane < C) {
            qr = RQ[(row0 + lane) * Hd + head];
            kr = RK[(row0 + lane) * Hd + head];
        }
        float dtv[VEC];
        load_f32<VEC>(dt + c0, dtv);
#pragma unroll
        for (int ai = Value ? 0 : 1; ai < (Value ? 1 : 3); ++ai) {
            const int a = ai == 0 ? 2 : ai - 1; // v, q, then k (k from the chunk's last row to its first)
            float cy[3][4] = {};
            float tp[TAPS][VEC], acc[TAPS][VEC], win[TAPS][VEC]; // win[j]: row r - 3 + j
            load_taps<VEC>(taps + (a * d + c0) * TAPS, tp);
#pragma unroll
            for (int j = 0; j < TAPS; ++j)
                for (int c = 0; c < VEC; ++c)
                    acc[j][c] = 0.f;
            const bf16 *pP = P + row0 * SP + a * d + c0;
            bf16 *pY = DY + row0 * SP + a * d + c0;
            if (a == 2) {
                const bf16 *pG = dV + row0 * d + c0;
#pragma unroll
                for (int j = 0; j < TAPS - 1; ++j)
                    load_blkz<VEC>(pP - (TAPS - 1 - j) * SP, before, win[j]);
#pragma unroll UNR
                for (int r = 0; r < C; ++r) {
                    float dy[VEC];
                    load_blkf<VEC>(pP + r * SP, win[3]);
                    load_blkf<VEC>(pG + r * d, dy);
#pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        const float x =
                            tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        const float sg = sigm(x);
                        dy[c] *= sg * (1.f + x * (1.f - sg)); // SiLU'
#pragma unroll
                        for (int j = 0; j < TAPS; ++j)
                            acc[j][c] += dy[c] * win[j][c];
                        win[0][c] = win[1][c];
                        win[1][c] = win[2][c];
                        win[2][c] = win[3][c];
                    }
                    {
                        if (r < 3)
                            store_blk<4>(top + (widx * 3 + r) * SP + a * d + c0, dy);
                        if (r >= 13)
                            store_blk<4>(pY + r * SP, dy);
                        float v[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float x = ld_round(dy[i]);
                            v[i] = tp[3][i] * cy[0][i] + tp[2][i] * cy[1][i] + tp[1][i] * cy[2][i] + tp[0][i] * x;
                            cy[0][i] = cy[1][i];
                            cy[1][i] = cy[2][i];
                            cy[2][i] = x;
                        }
                        if (r >= 3)
                            store_blk<4>(pY + (r - 3) * SP, v);
                    }
                }
            } else if (a == 0) {
                const bf16 *pF = F + row0 * d + c0;
                const bf16 *pG = dQB + row0 * d + c0;
                bf16 *pM = partial;
                float gam[VEC];
#pragma unroll
                for (int c = 0; c < VEC; ++c)
                    gam[c] = 0.f;
#pragma unroll
                for (int j = 0; j < TAPS - 1; ++j)
                    load_blkz<VEC>(pP - (TAPS - 1 - j) * SP, before, win[j]);
#pragma unroll UNR
                for (int r = 0; r < C; ++r) {
                    float f[VEC], dy[VEC], yu[VEC], sl[VEC], dgm[VEC], dot = 0.f;
                    load_blkf<VEC>(pP + r * SP, win[3]);
                    load_blkf<VEC>(pF + r * d, f);
                    load_blkf<VEC>(pG + r * d, dy);
                    *reinterpret_cast<uint2 *>(portion + 128 * r) = *reinterpret_cast<const uint2 *>(pF + r * d);
                    const float rr = __shfl_sync(0xffffffffu, qr, r);
#pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        const float x =
                            tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        const float sg = sigm(x);
                        sl[c] = sg * (1.f + x * (1.f - sg));
                        gam[c] += fl2 * sigm(ea * (f[c] + dtv[c]));
                        yu[c] = ld_round(x * sg * rr); // the unit vector as prep_k rounded it
                        dy[c] *= ex2(gam[c]);
                        dgm[c] = yu[c] * dy[c];
                        dot += dgm[c];
                    }
                    store_blk<VEC>(pM + r * 128, dgm);
                    dot = head_sum<GL>(dot);
#pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        dy[c] = rr * (dy[c] - yu[c] * dot) * sl[c]; // through the scaling to unit length, and SiLU'
#pragma unroll
                        for (int j = 0; j < TAPS; ++j)
                            acc[j][c] += dy[c] * win[j][c];
                        win[0][c] = win[1][c];
                        win[1][c] = win[2][c];
                        win[2][c] = win[3][c];
                    }
                    {
                        if (r < 3)
                            store_blk<4>(top + (widx * 3 + r) * SP + a * d + c0, dy);
                        if (r >= 13)
                            store_blk<4>(pY + r * SP, dy);
                        float v[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float x = ld_round(dy[i]);
                            v[i] = tp[3][i] * cy[0][i] + tp[2][i] * cy[1][i] + tp[1][i] * cy[2][i] + tp[0][i] * x;
                            cy[0][i] = cy[1][i];
                            cy[1][i] = cy[2][i];
                            cy[2][i] = x;
                        }
                        if (r >= 3)
                            store_blk<4>(pY + (r - 3) * SP, v);
                    }
                }
            } else {
                __syncwarp();
                const bf16 *pG = dKB + row0 * d + c0;
                const bf16 *pH = dKT + row0 * d + c0;
                const bf16 *pM = partial;
                bf16 *pE = DF + row0 * d + c0;
                float gam[VEC], run[VEC], pd[VEC], pal = 0.f;
                load_f32<VEC>(GAMC + widx * d + c0, gam);
                load_f32<VEC>(HC + widx * d + c0, run);
#pragma unroll
                for (int c = 0; c < VEC; ++c) {
                    gam[c] = lg2(gam[c]);
                    pd[c] = 0.f;
                }
#pragma unroll
                for (int j = 0; j < TAPS; ++j)
                    load_blkf<VEC>(pP + (C - TAPS + j) * SP, win[j]);
                // Load two rows ahead. Keep each vector packed until
                // its turn in the reverse decay recurrence.
                static_assert(VEC == 4);
                uint2 kb[2], kt[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    kb[j] = *reinterpret_cast<const uint2 *>(pG + (C - 1 - j) * d);
                    kt[j] = *reinterpret_cast<const uint2 *>(pH + (C - 1 - j) * d);
                }
#pragma unroll UNR
                for (int q = 0; q < C; ++q) {
                    const int r = C - 1 - q;
                    float f[VEC], d1[VEC], d2[VEC], dgm[VEC], dy[VEC], yu[VEC], sl[VEC], dot = 0.f;
                    load_blkf<VEC>(portion + 128 * r, f);
                    unpack4(kb[0], d1);
                    unpack4(kt[0], d2);
                    kb[0] = kb[1];
                    kt[0] = kt[1];
                    kb[1] = *reinterpret_cast<const uint2 *>(pG + max(0, r - 2) * d);
                    kt[1] = *reinterpret_cast<const uint2 *>(pH + max(0, r - 2) * d);
                    load_blkf<VEC>(pM + r * 128, dgm);
                    const float rr = __shfl_sync(0xffffffffu, kr, r);
#pragma unroll
                    for (int c = 0; c < VEC; ++c) { // g = floor s, s = sigmoid(z), z = ea (f + dt)
                        const float x =
                            tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        const float sg = sigm(x);
                        sl[c] = sg * (1.f + x * (1.f - sg));
                        const float z = ea * (f[c] + dtv[c]), sv = sigm(z);
                        const float e = ex2(gam[c]);
                        yu[c] = ld_round(x * sg * rr);
                        d1[c] *= e;
                        d2[c] *= rcp(e);
                        dy[c] = d1[c] + d2[c];
                        run[c] += dgm[c] + yu[c] * (d1[c] - d2[c]); // the gradient of this token's log decay
                        const float dz = run[c] * floor * sv * (1.f - sv);
                        pal += dz * z;
                        f[c] = dz * ea;
                        pd[c] += f[c];
                        gam[c] -= fl2 * sv; // gam of the token before
                        dot += dy[c] * yu[c];
                    }
                    store_blk<VEC>(pE + r * d, f);
                    dot = head_sum<GL>(dot);
#pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        dy[c] = rr * (dy[c] - yu[c] * dot) * sl[c];
#pragma unroll
                        for (int j = 0; j < TAPS; ++j)
                            acc[j][c] += dy[c] * win[j][c];
                        win[3][c] = win[2][c];
                        win[2][c] = win[1][c];
                        win[1][c] = win[0][c];
                    }
                    {
                        if (r < 3)
                            store_blk<4>(top + (widx * 3 + r) * SP + a * d + c0, dy);
                        if (r >= 13)
                            store_blk<4>(pY + r * SP, dy);
                        float v[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float x = ld_round(dy[i]);
                            v[i] = tp[3][i] * x + tp[2][i] * cy[0][i] + tp[1][i] * cy[1][i] + tp[0][i] * cy[2][i];
                            cy[2][i] = cy[1][i];
                            cy[1][i] = cy[0][i];
                            cy[0][i] = x;
                        }
                        if (r < 13)
                            store_blk<4>(pY + r * SP, v);
                    }
                    if (r > 0)
                        load_blkz<VEC>(pP + (r - TAPS) * SP, r >= TAPS || before, win[0]);
                }
                store_f32<VEC>(pdt + widx * d + c0, pd);
                pal = head_sum<GL>(pal);
                if (lane % GL == 0)
                    palog[widx * Hd + head] = pal;
            }
#pragma unroll
            for (int c = 0; c < VEC; ++c)
                *reinterpret_cast<float4 *>(ptaps + ((widx * 3 + a) * d + c0 + c) * TAPS) =
                    make_float4(acc[0][c], acc[1][c], acc[2][c], acc[3][c]);
        }
    }
    if (!Value && blockIdx.y == 0 && blockIdx.z == 0 && lane < Hd) {
        const float *pB = BETA + row0 * Hd + lane;
        const float *pG = dBETA + row0 * Hd + lane;
        float *pO = DBL + row0 * Hd + lane;
#pragma unroll UNR
        for (int r = 0; r < C; ++r) {
            const float be = pB[r * Hd];
            pO[r * Hd] = pG[r * Hd] * be * (1.f - be);
        }
    }
}
__global__ void fill_k(bf16 *dp, const bf16 *__restrict__ top, const float *__restrict__ taps, int N, int T, int base,
                       int size) {
    constexpr int SP = 3840;
    int row0 = blockIdx.x * 16, edge = blockIdx.y * 128 + threadIdx.x;
    if (edge >= size / 4)
        return;
    const bool after = (row0 + 16) % T != 0;
    int i = edge * 4 + base;
    float t[4][4], y[6][4];
    load_taps<4>(taps + 4 * i, t);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        load_blkf<4>(dp + (row0 + 13 + r) * SP + i, y[r]);
        load_blkz<4>(top + ((blockIdx.x + 1) * 3 + r) * SP + i, after, y[3 + r]);
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x[j] = t[3][j] * y[r][j] + t[2][j] * y[r + 1][j] + t[1][j] * y[r + 2][j] + t[0][j] * y[r + 3][j];
        store_blk<4>(dp + (row0 + 13 + r) * SP + i, x);
    }
}
// A KDA layer's output before W_o (src/ref_model.py kda_output): the read O of every head at unit rms, times the gain
// on [D] (the same for every head), times the gate sigmoid(GLG + gb).  RO [N, heads]: 1 / rms.
template <int PER, int D, int VEC>
__global__ void out_fwd_k(const bf16 *__restrict__ O, const bf16 *__restrict__ GLG, const float *__restrict__ gb,
                          const float *__restrict__ on, bf16 *__restrict__ Y, float *__restrict__ RO, int N,
                          float eps) {
    constexpr int NV = PER / VEC, d = PER * 32, GL = D / VEC, Hd = d / D;
    const int lane = threadIdx.x & 31;
    const long long row0 = ((long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * C;
    if (row0 >= N)
        return;
    for (int b = blockIdx.y; b < NV; b += gridDim.y) {
        const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
        float gbv[VEC], onv[VEC];
        load_f32<VEC>(gb + c0, gbv);
        load_f32<VEC>(on + c0 % D, onv);
        const bf16 *pO = O + row0 * d + c0;
        const bf16 *pG = GLG + row0 * d + c0;
        bf16 *pY = Y + row0 * d + c0;
        float *pR = RO + row0 * Hd + head;
#pragma unroll 4
        for (int r = 0; r < C; ++r) {
            float o[VEC], gl[VEC], ss = 0.f;
            load_blkf<VEC>(pO + r * d, o);
            load_blkf<VEC>(pG + r * d, gl);
#pragma unroll
            for (int c = 0; c < VEC; ++c)
                ss += o[c] * o[c];
            const float rr = rsqrtf(head_sum<GL>(ss) * (1.f / D) + eps);
            if (lane % GL == 0)
                pR[r * Hd] = rr;
#pragma unroll
            for (int c = 0; c < VEC; ++c)
                o[c] *= rr * onv[c] * sigm(gl[c] + gbv[c]);
            store_blk<VEC>(pY + r * d, o);
        }
    }
}

// The gradient of out_fwd_k: dO and dGL (bf16), and this warp's part of the gradients of gb and of on (pgb, pon
// [warps][d]; on's is summed over the heads afterwards).
template <int PER, int D, int VEC>
__global__ void out_bwd_k(const bf16 *__restrict__ dY, const bf16 *__restrict__ O, const bf16 *__restrict__ GLG,
                          const float *__restrict__ RO, const float *__restrict__ gb, const float *__restrict__ on,
                          bf16 *__restrict__ dO, bf16 *__restrict__ dGL, float *__restrict__ pgb,
                          float *__restrict__ pon, int N) {
    constexpr int NV = PER / VEC, d = PER * 32, GL = D / VEC, Hd = d / D;
    const int lane = threadIdx.x & 31;
    const long long widx = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = widx * C;
    if (row0 >= N)
        return;
    for (int b = blockIdx.y; b < NV; b += gridDim.y) {
        const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
        float gbv[VEC], onv[VEC], pg[VEC], po[VEC];
        load_f32<VEC>(gb + c0, gbv);
        load_f32<VEC>(on + c0 % D, onv);
#pragma unroll
        for (int c = 0; c < VEC; ++c) {
            pg[c] = 0.f;
            po[c] = 0.f;
        }
        const bf16 *pD = dY + row0 * d + c0;
        const bf16 *pO = O + row0 * d + c0;
        const bf16 *pG = GLG + row0 * d + c0;
        const float *pR = RO + row0 * Hd + head;
        bf16 *pA = dO + row0 * d + c0;
        bf16 *pB = dGL + row0 * d + c0;
#pragma unroll 4
        for (int r = 0; r < C; ++r) {
            float dy[VEC], o[VEC], gl[VEC], t = 0.f;
            load_blkf<VEC>(pD + r * d, dy);
            load_blkf<VEC>(pO + r * d, o);
            load_blkf<VEC>(pG + r * d, gl);
            const float rr = pR[r * Hd];
#pragma unroll
            for (int c = 0; c < VEC; ++c) {
                const float sg = sigm(gl[c] + gbv[c]);
                o[c] *= rr; // the read at unit rms
                const float w = dy[c] * o[c] * sg;
                po[c] += w;
                gl[c] = w * onv[c] * (1.f - sg);
                pg[c] += gl[c];
                dy[c] *= onv[c] * sg; // gradient of the read at unit rms
                t += dy[c] * o[c];
            }
            t = head_sum<GL>(t) * (1.f / D);
#pragma unroll
            for (int c = 0; c < VEC; ++c)
                dy[c] = rr * (dy[c] - o[c] * t);
            store_blk<VEC>(pA + r * d, dy);
            store_blk<VEC>(pB + r * d, gl);
        }
        store_f32<VEC>(pgb + widx * d + c0, pg);
        store_f32<VEC>(pon + widx * d + c0, po);
    }
}
// The narrow dW product is split into eight consecutive K ranges by
// cuBLAS. Add the rounded partials in ascending order in fp32. The final
// bf16 store of that GEMM uses round-to-nearest-even, including ties.
__device__ __forceinline__ float rounded_product(float x) {
    unsigned short v;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(v) : "f"(x));
    return __uint_as_float(unsigned(v) << 16);
}
__global__ void merge_aux_k(const bf16 *__restrict__ parts, float4 *__restrict__ grad) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 266 * 1280 / 4)
        return;
    float x[4] = {};
    const bf16 *p = parts + 6 * 1280 + 4 * j;
    float4 prev = grad[j];
#pragma unroll
    for (int part = 0; part < 8; ++part) {
        float add[4];
        load_blkf<4>(p + part * 272 * 1280, add);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            x[i] = __fadd_rn(x[i], add[i]);
    }
    grad[j] = make_float4(prev.x + rounded_product(x[0]), prev.y + rounded_product(x[1]),
                          prev.z + rounded_product(x[2]), prev.w + rounded_product(x[3]));
}
} // namespace kda
extern "C" int pairf(const bf16 *P, const bf16 *F, const bf16 *BL, const float *taps, const float *ea, const float *dt,
                     bf16 *q, bf16 *k, bf16 *t, bf16 *v, float *gamc, float *beta, float *rq, float *rk, bf16 *mats,
                     int N, int T, int blw, float floor, float eps, cudaStream_t s) {
    dim3 grid(N / 32, 10);
    if (mats)
        kda::joint_k<true, 2>
            <<<grid, 64, 0, s>>>(P, F, BL, taps, ea, dt, q, k, t, gamc, beta, rq, rk, mats, N, T, blw, floor, eps);
    else
        kda::joint_k<false, 4>
            <<<grid, 64, 0, s>>>(P, F, BL, taps, ea, dt, q, k, t, gamc, beta, rq, rk, mats, N, T, blw, floor, eps);
    kda::v_k<4><<<dim3(N / 64, 10), 128, 0, s>>>(P, taps, v, N, T);
    return cudaGetLastError();
}
extern "C" int post(const bf16 *P, const bf16 *F, const float *rq, const float *rk, const float *beta, const float *gc,
                    const bf16 *dq, const bf16 *dk, const bf16 *dkt, const bf16 *dv, const float *hc, const float *db,
                    const float *taps, const float *ea, const float *dt, bf16 *dy, bf16 *df, float *dbl, float *ptaps,
                    float *pdt, float *palog, bf16 *top, int N, int T, float floor, int value, cudaStream_t s) {
    // dV is complete as soon as the reverse scan finishes. It can
    // traverse the convolution while the matrix gradients run.
    if (value)
        kda::prep_bwd_k<40, 128, 4, true, 16, 1><<<dim3(N / 32, 10), 64, 0, s>>>(P, F, rq, rk, beta, gc, dq, dk, dkt,
                                                                                 dv, hc, db, taps, ea, dt, dy, df, dbl,
                                                                                 ptaps, pdt, palog, top, N, T, floor);
    else
        kda::prep_bwd_k<40, 128, 4, false, 2, 7><<<dim3(N / 32, 10), 64, 0, s>>>(P, F, rq, rk, beta, gc, dq, dk, dkt,
                                                                                 dv, hc, db, taps, ea, dt, dy, df, dbl,
                                                                                 ptaps, pdt, palog, top, N, T, floor);

    int base = value ? 2560 : 0, size = value ? 1280 : 2560;
    kda::fill_k<<<dim3(N / 16, (size + 511) / 512), 128, 0, s>>>(dy, top, taps, N, T, base, size);
    return cudaGetLastError();
}
extern "C" int out(const bf16 *o, const bf16 *glg, const float *gb, const float *on, bf16 *y, float *ro, int N,
                   float eps, cudaStream_t s) {
    kda::out_fwd_k<40, 128, 8><<<dim3(N / 128, 5), 256, 0, s>>>(o, glg, gb, on, y, ro, N, eps);
    return cudaGetLastError();
}
extern "C" int out_grad(const bf16 *dy, const bf16 *o, const bf16 *glg, const float *ro, const float *gb,
                        const float *on, bf16 *dO, bf16 *dGL, float *pgb, float *pon, int N, cudaStream_t s) {
    kda::out_bwd_k<40, 128, 4><<<dim3(N / 32, 10), 64, 0, s>>>(dy, o, glg, ro, gb, on, dO, dGL, pgb, pon, N);
    return cudaGetLastError();
}

extern "C" int merge_aux(const bf16 *parts, float4 *grad, cudaStream_t s) {
    kda::merge_aux_k<<<(266 * 1280 / 4 + 255) / 256, 256, 0, s>>>(parts, grad);
    return cudaGetLastError();
}
