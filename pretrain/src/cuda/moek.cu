// CUDA kernels for the dense trunk, routing, SwiGLU backward and cross-entropy of the MoE model.
// One warp owns one row at a time and every row reduction is a warp shuffle. A lane owns PER = width/32 columns,
// interleaved so that each load / store instruction of the warp covers one contiguous span of the row:
//     column(lane, j) = (j / VEC) * 32 * VEC + lane * VEC + j % VEC,   VEC = bf16 values per vector load.
// Storage is bf16, arithmetic fp32.
#include <cuda_runtime.h>
#include <cstdint>

typedef unsigned short bf16;
#define MIX_MAX 20                   // room for the sources of a depth mix (compiled for up to 17: the looped 16-layer
                                     // model, 32 layer passes in 16 blocks; the saved alpha, rs, lg are [rows, MIX_MAX])
struct Slots { long long s[MIX_MAX]; };

__device__ __forceinline__ unsigned int f2bf(float f) {            // round to nearest even
    unsigned int u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}
__device__ __forceinline__ float warp_sum(float x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// A lane's PER values of a row: NV vectors of VEC adjacent columns, vector i at columns (i * 32 + lane) * VEC.
template <int PER> struct VecOf { static constexpr int v = (PER % 8 == 0) ? 8 : ((PER % 4 == 0) ? 4 : ((PER % 2 == 0) ? 2 : PER)); };
template <int PER, int V = VecOf<PER>::v> struct Lay {
    static constexpr int VEC = V;
    static constexpr int NV = PER / VEC;
    static __device__ __forceinline__ int col(int lane, int j) { return (j / VEC) * 32 * VEC + lane * VEC + (j % VEC); }
};

// Packed row fragments: raw[PER/2] holds the lane's PER bf16 values, two per 32-bit word.
template <int PER, int V = VecOf<PER>::v> __device__ __forceinline__ void load_raw(const bf16* __restrict__ rowp, int lane, unsigned int* raw) {
    for (int i = 0; i < Lay<PER, V>::NV; ++i) {
        const bf16* p = rowp + (i * 32 + lane) * V;
        if (V == 8) {
            uint4 x = *reinterpret_cast<const uint4*>(p);
            raw[4 * i] = x.x; raw[4 * i + 1] = x.y; raw[4 * i + 2] = x.z; raw[4 * i + 3] = x.w;
        } else if (V == 4) {
            uint2 x = *reinterpret_cast<const uint2*>(p);
            raw[2 * i] = x.x; raw[2 * i + 1] = x.y;
        } else if (V == 2) {
            raw[i] = *reinterpret_cast<const unsigned int*>(p);
        } else {
            for (int j = 0; j < PER / 2; ++j) raw[j] = (unsigned int)p[2 * j] | ((unsigned int)p[2 * j + 1] << 16);
        }
    }
}
template <int PER, int V = VecOf<PER>::v> __device__ __forceinline__ void store_raw(bf16* __restrict__ rowp, int lane, const unsigned int* raw) {
    for (int i = 0; i < Lay<PER, V>::NV; ++i) {
        bf16* p = rowp + (i * 32 + lane) * V;
        if (V == 8) {
            uint4 x; x.x = raw[4 * i]; x.y = raw[4 * i + 1]; x.z = raw[4 * i + 2]; x.w = raw[4 * i + 3];
            *reinterpret_cast<uint4*>(p) = x;
        } else if (V == 4) {
            uint2 x; x.x = raw[2 * i]; x.y = raw[2 * i + 1];
            *reinterpret_cast<uint2*>(p) = x;
        } else if (V == 2) {
            *reinterpret_cast<unsigned int*>(p) = raw[i];
        } else {
            for (int j = 0; j < PER / 2; ++j) { p[2 * j] = (bf16)(raw[j] & 0xffffu); p[2 * j + 1] = (bf16)(raw[j] >> 16); }
        }
    }
}
__device__ __forceinline__ float raw_get(const unsigned int* raw, int j) {
    return (j & 1) ? __uint_as_float(raw[j >> 1] & 0xffff0000u) : __uint_as_float(raw[j >> 1] << 16);
}
template <int PER, int V = VecOf<PER>::v> __device__ __forceinline__ void load_bf(const bf16* __restrict__ rowp, int lane, float* v) {
    unsigned int raw[PER / 2];
    load_raw<PER, V>(rowp, lane, raw);
    for (int j = 0; j < PER; ++j) v[j] = raw_get(raw, j);
}
template <int PER, int V = VecOf<PER>::v> __device__ __forceinline__ void store_bf(bf16* __restrict__ rowp, int lane, const float* v) {
    unsigned int raw[PER / 2];
    for (int j = 0; j < PER / 2; ++j) raw[j] = f2bf(v[2 * j]) | (f2bf(v[2 * j + 1]) << 16);
    store_raw<PER, V>(rowp, lane, raw);
}

// ---------------------------------------------------------------------------------------------------------------
// Block attention residual + pre-norm. Templated on the number of sources S so the S source rows stay in registers
// (packed bf16): every source is read from memory once per kernel.
// Forward: saves alpha, source rstd, logits and the rstd of h for the backward kernel.
// ---------------------------------------------------------------------------------------------------------------
template <int PER, int S>
__global__ void mix_fwd_k(const bf16* __restrict__ trunk, Slots sl, const float* __restrict__ wg,
                          const float* __restrict__ gain, bf16* __restrict__ out, float* __restrict__ alpha_o,
                          float* __restrict__ rs_o, float* __restrict__ lg_o, float* __restrict__ rh_o,
                          int N, float eps, int rpw, int vn) {
    // (every loop over the sources and the columns unrolled, so that the S source rows stay in registers; the gain is
    // read at the end from the cache, not held: at d 1,024 the kernel spilled with both in registers)
    const int d = PER * 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long row0 = ((long long)blockIdx.x * wpb + warp) * rpw;
    const float inv_d = 1.0f / d;
    float w[PER];
    #pragma unroll
    for (int j = 0; j < PER; ++j) w[j] = wg[Lay<PER>::col(lane, j)];
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) return;
        unsigned int raw[S][PER / 2];
        float al[S], rsv[S], lgv[S];
        float mx = -3.0e38f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            load_raw<PER>(trunk + (sl.s[i] * N + row) * d, lane, raw[i]);
            float ss = 0.f, dt = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) { const float v = raw_get(raw[i], j); ss += v * v; dt += v * w[j]; }
            ss = warp_sum(ss); dt = warp_sum(dt);
            rsv[i] = rsqrtf(ss * inv_d + eps);
            lgv[i] = dt * rsv[i];
            mx = fmaxf(mx, lgv[i]);
        }
        float tot = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) { al[i] = __expf(lgv[i] - mx); tot += al[i]; }
        const float itot = 1.0f / tot;
        float h[PER];
        #pragma unroll
        for (int j = 0; j < PER; ++j) h[j] = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            al[i] *= itot;
            const float a = vn ? al[i] * rsv[i] : al[i];     // vn: every source's value to unit rms too
            #pragma unroll
            for (int j = 0; j < PER; ++j) h[j] += a * raw_get(raw[i], j);
        }
        float hh = 0.f;
        #pragma unroll
        for (int j = 0; j < PER; ++j) hh += h[j] * h[j];
        const float rh = rsqrtf(warp_sum(hh) * inv_d + eps);
        #pragma unroll
        for (int j = 0; j < PER; ++j) h[j] *= rh * __ldg(gain + Lay<PER>::col(lane, j));
        store_bf<PER>(out + row * d, lane, h);
        #pragma unroll
        for (int i = 0; i < S; ++i)
            if (lane == i) { alpha_o[row * MIX_MAX + i] = al[i]; rs_o[row * MIX_MAX + i] = rsv[i]; lg_o[row * MIX_MAX + i] = lgv[i]; }
        if (lane == 31) rh_o[row] = rh;
    }
}

// Backward: adds (or stores) every source's gradient into its gradient slot; writes this warp's partial sums for
// the pre-norm gain gradient (pg) and the depth query gradient (pw). Those sums are kept in shared memory (a warp's
// own [2][d]), not in registers, and the loops are unrolled: at d 1,024 the kernel spilled up to 3 KB per thread.
template <int PER, int S>
__global__ void mix_bwd_k(bf16* __restrict__ trunk, Slots sl, Slots gsl, const bf16* __restrict__ du_p,
                          const float* __restrict__ wg, const float* __restrict__ gain,
                          const float* __restrict__ alpha_i, const float* __restrict__ rs_i,
                          const float* __restrict__ lg_i, const float* __restrict__ rh_i, float* __restrict__ pg,
                          float* __restrict__ pw, int N, float scale, int rpw, int store, int vn) {
    const int d = PER * 32;
    extern __shared__ float msm[];                       // [warps][2][d]: pg, pw of each warp
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long widx = (long long)blockIdx.x * wpb + warp;
    const long long row0 = widx * rpw;
    const float inv_d = 1.0f / d;
    float* pgs = msm + warp * 2 * d;
    float* pws = pgs + d;
    #pragma unroll
    for (int j = 0; j < PER; ++j) { pgs[Lay<PER>::col(lane, j)] = 0.f; pws[Lay<PER>::col(lane, j)] = 0.f; }
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) break;
        unsigned int raw[S][PER / 2];
        float al[S], da[S], fv[S];
        float dh[PER];
        {
            float h[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) h[j] = 0.f;
            #pragma unroll
            for (int i = 0; i < S; ++i) {
                al[i] = alpha_i[row * MIX_MAX + i];
                fv[i] = vn ? rs_i[row * MIX_MAX + i] : 1.f;      // the factor on source i's value
                load_raw<PER>(trunk + (sl.s[i] * N + row) * d, lane, raw[i]);
                const float a = al[i] * fv[i];
                #pragma unroll
                for (int j = 0; j < PER; ++j) h[j] += a * raw_get(raw[i], j);
            }
            const float rh = rh_i[row];
            load_bf<PER>(du_p + row * d, lane, dh);
            float t = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int col = Lay<PER>::col(lane, j);
                const float du = dh[j] * scale, hn = h[j] * rh;
                pgs[col] += du * hn;
                dh[j] = du * __ldg(gain + col);
                h[j] = hn;
                t += dh[j] * hn;
            }
            t = warp_sum(t) * inv_d;
            #pragma unroll
            for (int j = 0; j < PER; ++j) dh[j] = (dh[j] - h[j] * t) * rh;
        }
        float sda = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float a = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) a += raw_get(raw[i], j) * dh[j];
            da[i] = warp_sum(a) * fv[i];
            sda += al[i] * da[i];
        }
        // the gradient slots: source i + 1's is read before source i's is written (the compiler cannot move a read of
        // trunk past a write to it, so without this every read waited for the one before)
        unsigned int gnext[PER / 2];
        if (!store) load_raw<PER>(trunk + (gsl.s[0] * N + row) * d, lane, gnext);
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float rsv = rs_i[row * MIX_MAX + i], lgv = lg_i[row * MIX_MAX + i];
            const float dl = al[i] * (da[i] - sda);
            const float c = dl * rsv, e = (dl * lgv + (vn ? al[i] * da[i] : 0.f)) * rsv * rsv * inv_d;
            unsigned int gcur[PER / 2];
            #pragma unroll
            for (int w = 0; w < PER / 2; ++w) gcur[w] = store ? 0u : gnext[w];
            if (!store && i + 1 < S) load_raw<PER>(trunk + (gsl.s[i + 1] * N + row) * d, lane, gnext);
            float g[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int col = Lay<PER>::col(lane, j);
                const float v = raw_get(raw[i], j);
                pws[col] += c * v;
                g[j] = raw_get(gcur, j) + al[i] * fv[i] * dh[j] + c * __ldg(wg + col) - e * v;
            }
            store_bf<PER>(trunk + (gsl.s[i] * N + row) * d, lane, g);
        }
    }
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int col = Lay<PER>::col(lane, j);
        pg[widx * d + col] = pgs[col];
        pw[widx * d + col] = pws[col];
    }
}

// The backward at d 1,024 (PER 32), where a row of every source does not fit the registers next to the rest: the S
// source rows and du of the next row are fetched into the warp's shared memory (cp.async) while this row is worked on,
// and every pass reads them from there. A lane reads only the 16-byte pieces it fetched itself, so no warp-wide wait
// is needed. Shared memory per warp: 2 buffers x (S + 1) rows of d bf16, and pg, pw [2][d] fp32.
__device__ __forceinline__ void mcp16(void* dst, const void* src) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
}
template <int S> struct Mix2 { static constexpr int bytes = 2 * (S + 1) * 1024 * 2 + 2 * 1024 * 4; };    // per warp
template <int S>
__global__ void mix_bwd2_k(bf16* __restrict__ trunk, Slots sl, Slots gsl, const bf16* __restrict__ du_p,
                           const float* __restrict__ wg, const float* __restrict__ gain,
                           const float* __restrict__ alpha_i, const float* __restrict__ rs_i,
                           const float* __restrict__ lg_i, const float* __restrict__ rh_i, float* __restrict__ pg,
                           float* __restrict__ pw, int N, float scale, int rpw, int store, int vn) {
    constexpr int PER = 32, d = 1024, NV = 4;                // 4 pieces of 8 bf16 per lane and row
    extern __shared__ __align__(16) unsigned char msb[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long widx = (long long)blockIdx.x * wpb + warp;
    const long long row0 = widx * rpw;
    if (row0 >= N) return;                                   // (warps past the rows: their pg / pw rows are not read)
    const float inv_d = 1.0f / d;
    unsigned char* wb = msb + warp * Mix2<S>::bytes;
    uint4* buf = reinterpret_cast<uint4*>(wb);               // [2][S + 1][NV][32]: sources 0..S-1, then du
    float* pgs = reinterpret_cast<float*>(wb + 2 * (S + 1) * d * 2);
    float* pws = pgs + d;
    #pragma unroll
    for (int j = 0; j < PER; ++j) { pgs[Lay<PER>::col(lane, j)] = 0.f; pws[Lay<PER>::col(lane, j)] = 0.f; }
    auto fetch = [&](long long row, int b) {
        #pragma unroll
        for (int i = 0; i <= S; ++i) {
            const bf16* src = i < S ? trunk + (sl.s[i] * N + row) * d : du_p + row * d;
            #pragma unroll
            for (int v = 0; v < NV; ++v) mcp16(buf + ((b * (S + 1) + i) * NV + v) * 32 + lane, src + (v * 32 + lane) * 8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto piece = [&](int b, int i, int v) { return buf[((b * (S + 1) + i) * NV + v) * 32 + lane]; };
    if (row0 < N) fetch(row0, 0);
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) break;
        const int b = r & 1;
        if (r + 1 < rpw && row + 1 < N) { fetch(row + 1, b ^ 1); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        float al[S], da[S], fv[S];
        float dh[PER];
        {
            float h[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) h[j] = 0.f;
            #pragma unroll
            for (int i = 0; i < S; ++i) {
                al[i] = alpha_i[row * MIX_MAX + i];
                fv[i] = vn ? rs_i[row * MIX_MAX + i] : 1.f;
                const float a = al[i] * fv[i];
                #pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const uint4 x = piece(b, i, v);
                    const unsigned int w4[4] = {x.x, x.y, x.z, x.w};
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) h[v * 8 + e] += a * raw_get(w4, e);
                }
            }
            const float rh = rh_i[row];
            #pragma unroll
            for (int v = 0; v < NV; ++v) {
                const uint4 x = piece(b, S, v);
                const unsigned int w4[4] = {x.x, x.y, x.z, x.w};
                #pragma unroll
                for (int e = 0; e < 8; ++e) dh[v * 8 + e] = raw_get(w4, e);
            }
            float t = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int col = Lay<PER>::col(lane, j);
                const float du = dh[j] * scale, hn = h[j] * rh;
                pgs[col] += du * hn;
                dh[j] = du * __ldg(gain + col);
                h[j] = hn;
                t += dh[j] * hn;
            }
            t = warp_sum(t) * inv_d;
            #pragma unroll
            for (int j = 0; j < PER; ++j) dh[j] = (dh[j] - h[j] * t) * rh;
        }
        float sda = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float a = 0.f;
            #pragma unroll
            for (int v = 0; v < NV; ++v) {
                const uint4 x = piece(b, i, v);
                const unsigned int w4[4] = {x.x, x.y, x.z, x.w};
                #pragma unroll
                for (int e = 0; e < 8; ++e) a += raw_get(w4, e) * dh[v * 8 + e];
            }
            da[i] = warp_sum(a) * fv[i];
            sda += al[i] * da[i];
        }
        unsigned int gnext[PER / 2];
        if (!store) load_raw<PER>(trunk + (gsl.s[0] * N + row) * d, lane, gnext);
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float rsv = rs_i[row * MIX_MAX + i], lgv = lg_i[row * MIX_MAX + i];
            const float dl = al[i] * (da[i] - sda);
            const float c = dl * rsv, e = (dl * lgv + (vn ? al[i] * da[i] : 0.f)) * rsv * rsv * inv_d;
            unsigned int gcur[PER / 2];
            #pragma unroll
            for (int w = 0; w < PER / 2; ++w) gcur[w] = store ? 0u : gnext[w];
            if (!store && i + 1 < S) load_raw<PER>(trunk + (gsl.s[i + 1] * N + row) * d, lane, gnext);
            float g[PER];
            #pragma unroll
            for (int v = 0; v < NV; ++v) {
                const uint4 x = piece(b, i, v);
                const unsigned int w4[4] = {x.x, x.y, x.z, x.w};
                #pragma unroll
                for (int e2 = 0; e2 < 8; ++e2) {
                    const int j = v * 8 + e2, col = Lay<PER>::col(lane, j);
                    const float vv = raw_get(w4, e2);
                    pws[col] += c * vv;
                    g[j] = raw_get(gcur, j) + al[i] * fv[i] * dh[j] + c * __ldg(wg + col) - e * vv;
                }
            }
            store_bf<PER>(trunk + (gsl.s[i] * N + row) * d, lane, g);
        }
    }
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int col = Lay<PER>::col(lane, j);
        pg[widx * d + col] = pgs[col];
        pw[widx * d + col] = pws[col];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The depth mix for many sources (the looped model: up to 17 at d 1,024), where one warp cannot hold a row of every
// source: a row belongs to a group of WPR warps, each warp to its own d / WPR columns (PER per lane), so the S source
// pieces stay in registers. Row sums: each warp's shuffle sum, then the group's warps through shared memory and a
// named barrier per group (two buffers, used in turn, so one barrier per reduction suffices). Same arithmetic as
// mix_fwd_k / mix_bwd_k; pg, pw: one row per group of rpw rows (as one row per warp there).
// ---------------------------------------------------------------------------------------------------------------
#define MIX3_GPB 2                                         // groups per block
__device__ __forceinline__ void group_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

template <int PER, int S, int WPR, int GPB = MIX3_GPB>
__global__ void mix_fwd3_k(const bf16* __restrict__ trunk, Slots sl, const float* __restrict__ wg,
                           const float* __restrict__ gain, bf16* __restrict__ out, float* __restrict__ alpha_o,
                           float* __restrict__ rs_o, float* __restrict__ lg_o, float* __restrict__ rh_o,
                           int N, float eps, int rpw, int vn) {
    constexpr int d = WPR * 32 * PER;
    __shared__ float redA[GPB][WPR][2 * S], redB[GPB][WPR];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gib = warp / WPR, wr = warp % WPR;
    const long long row0 = ((long long)blockIdx.x * GPB + gib) * rpw;
    const int coff = wr * 32 * PER, bar = 1 + gib;
    const float inv_d = 1.0f / d;
    float w[PER];
    #pragma unroll
    for (int j = 0; j < PER; ++j) w[j] = wg[coff + Lay<PER>::col(lane, j)];
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) return;
        unsigned int raw[S][PER / 2];
        float al[S], rsv[S], lgv[S];
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            load_raw<PER>(trunk + (sl.s[i] * N + row) * d + coff, lane, raw[i]);
            float ss = 0.f, dt = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) { const float v = raw_get(raw[i], j); ss += v * v; dt += v * w[j]; }
            ss = warp_sum(ss); dt = warp_sum(dt);
            if (lane == 0) { redA[gib][wr][i] = ss; redA[gib][wr][S + i] = dt; }
        }
        group_bar(bar, WPR * 32);
        float mx = -3.0e38f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float ss = 0.f, dt = 0.f;
            #pragma unroll
            for (int q = 0; q < WPR; ++q) { ss += redA[gib][q][i]; dt += redA[gib][q][S + i]; }
            rsv[i] = rsqrtf(ss * inv_d + eps);
            lgv[i] = dt * rsv[i];
            mx = fmaxf(mx, lgv[i]);
        }
        float tot = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) { al[i] = __expf(lgv[i] - mx); tot += al[i]; }
        const float itot = 1.0f / tot;
        float h[PER];
        #pragma unroll
        for (int j = 0; j < PER; ++j) h[j] = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            al[i] *= itot;
            const float a = vn ? al[i] * rsv[i] : al[i];
            #pragma unroll
            for (int j = 0; j < PER; ++j) h[j] += a * raw_get(raw[i], j);
        }
        float hh = 0.f;
        #pragma unroll
        for (int j = 0; j < PER; ++j) hh += h[j] * h[j];
        hh = warp_sum(hh);
        if (lane == 0) redB[gib][wr] = hh;
        group_bar(bar, WPR * 32);
        hh = 0.f;
        #pragma unroll
        for (int q = 0; q < WPR; ++q) hh += redB[gib][q];
        const float rh = rsqrtf(hh * inv_d + eps);
        #pragma unroll
        for (int j = 0; j < PER; ++j) h[j] *= rh * __ldg(gain + coff + Lay<PER>::col(lane, j));
        store_bf<PER>(out + row * d + coff, lane, h);
        if (wr == 0) {
            #pragma unroll
            for (int i = 0; i < S; ++i)
                if (lane == i) { alpha_o[row * MIX_MAX + i] = al[i]; rs_o[row * MIX_MAX + i] = rsv[i]; lg_o[row * MIX_MAX + i] = lgv[i]; }
            if (lane == 31) rh_o[row] = rh;
        }
    }
}

template <int PER, int S, int WPR, int GPB = MIX3_GPB>
__global__ void mix_bwd3_k(bf16* __restrict__ trunk, Slots sl, Slots gsl, const bf16* __restrict__ du_p,
                           const float* __restrict__ wg, const float* __restrict__ gain,
                           const float* __restrict__ alpha_i, const float* __restrict__ rs_i,
                           const float* __restrict__ lg_i, const float* __restrict__ rh_i, float* __restrict__ pg,
                           float* __restrict__ pw, int N, float scale, int rpw, int store, int vn) {
    constexpr int d = WPR * 32 * PER;
    __shared__ float redA[GPB][WPR], redB[GPB][WPR][S];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gib = warp / WPR, wr = warp % WPR;
    const long long gidx = (long long)blockIdx.x * GPB + gib;
    const long long row0 = gidx * rpw;
    if (row0 >= N) return;                                   // (whole groups past the rows: their pg / pw rows are not read)
    const int coff = wr * 32 * PER, bar = 1 + gib;
    const float inv_d = 1.0f / d;
    float pgr[PER], pwr[PER];
    #pragma unroll
    for (int j = 0; j < PER; ++j) { pgr[j] = 0.f; pwr[j] = 0.f; }
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) break;
        unsigned int raw[S][PER / 2];
        float al[S], da[S], fv[S];
        float dh[PER];
        {
            float h[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) h[j] = 0.f;
            #pragma unroll
            for (int i = 0; i < S; ++i) {
                al[i] = alpha_i[row * MIX_MAX + i];
                fv[i] = vn ? rs_i[row * MIX_MAX + i] : 1.f;
                load_raw<PER>(trunk + (sl.s[i] * N + row) * d + coff, lane, raw[i]);
                const float a = al[i] * fv[i];
                #pragma unroll
                for (int j = 0; j < PER; ++j) h[j] += a * raw_get(raw[i], j);
            }
            const float rh = rh_i[row];
            load_bf<PER>(du_p + row * d + coff, lane, dh);
            float t = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int col = coff + Lay<PER>::col(lane, j);
                const float du = dh[j] * scale, hn = h[j] * rh;
                pgr[j] += du * hn;
                dh[j] = du * __ldg(gain + col);
                h[j] = hn;
                t += dh[j] * hn;
            }
            t = warp_sum(t);
            if (lane == 0) redA[gib][wr] = t;
            group_bar(bar, WPR * 32);
            t = 0.f;
            #pragma unroll
            for (int q = 0; q < WPR; ++q) t += redA[gib][q];
            t *= inv_d;
            #pragma unroll
            for (int j = 0; j < PER; ++j) dh[j] = (dh[j] - h[j] * t) * rh;
        }
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float a = 0.f;
            #pragma unroll
            for (int j = 0; j < PER; ++j) a += raw_get(raw[i], j) * dh[j];
            a = warp_sum(a);
            if (lane == 0) redB[gib][wr][i] = a;
        }
        group_bar(bar, WPR * 32);
        float sda = 0.f;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float a = 0.f;
            #pragma unroll
            for (int q = 0; q < WPR; ++q) a += redB[gib][q][i];
            da[i] = a * fv[i];
            sda += al[i] * da[i];
        }
        unsigned int gnext[PER / 2];
        if (!store) load_raw<PER>(trunk + (gsl.s[0] * N + row) * d + coff, lane, gnext);
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float rsv = rs_i[row * MIX_MAX + i], lgv = lg_i[row * MIX_MAX + i];
            const float dl = al[i] * (da[i] - sda);
            const float c = dl * rsv, e = (dl * lgv + (vn ? al[i] * da[i] : 0.f)) * rsv * rsv * inv_d;
            unsigned int gcur[PER / 2];
            #pragma unroll
            for (int q = 0; q < PER / 2; ++q) gcur[q] = store ? 0u : gnext[q];
            if (!store && i + 1 < S) load_raw<PER>(trunk + (gsl.s[i + 1] * N + row) * d + coff, lane, gnext);
            float g[PER];
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int col = coff + Lay<PER>::col(lane, j);
                const float v = raw_get(raw[i], j);
                pwr[j] += c * v;
                g[j] = raw_get(gcur, j) + al[i] * fv[i] * dh[j] + c * __ldg(wg + col) - e * v;
            }
            store_bf<PER>(trunk + (gsl.s[i] * N + row) * d + coff, lane, g);
        }
    }
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int col = coff + Lay<PER>::col(lane, j);
        pg[gidx * d + col] = pgr[j];
        pw[gidx * d + col] = pwr[j];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Routing: fp32 sigmoid scores, selection bias, exact top-k by k successive arg-maxes (ties -> lower index).
// The logits may arrive as `pieces` = 3 fp32 parts [N, 3E] to be summed (exact fp32 logits from bf16 tensor cores).
// ---------------------------------------------------------------------------------------------------------------
template <int PER>
__global__ void route_k(const float* __restrict__ logit, const float* __restrict__ bias, int* __restrict__ idx,
                        float* __restrict__ ssel, float* __restrict__ ssum, int N, int E, int K, int rpw, int pieces) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long row0 = ((long long)blockIdx.x * wpb + warp) * rpw;
    const int c0 = lane * PER;
    float b[PER];
    for (int j = 0; j < PER; ++j) b[j] = (c0 + j < E) ? bias[c0 + j] : 0.f;
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) return;
        float s[PER], sel[PER];
        for (int j = 0; j < PER; ++j) {
            if (c0 + j < E) {
                const float* lp = logit + row * (long long)(E * pieces) + c0 + j;
                float x = lp[0];
                if (pieces == 3) x = (x + lp[E]) + lp[2 * E];
                s[j] = 1.0f / (1.0f + expf(-x));
                sel[j] = s[j] + b[j];
            } else { s[j] = 0.f; sel[j] = -3.0e38f; }
        }
        float tot = 0.f;
        for (int k = 0; k < K; ++k) {
            float bv = sel[0]; int bi = c0;
            for (int j = 1; j < PER; ++j) if (sel[j] > bv) { bv = sel[j]; bi = c0 + j; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            float sv = 0.f;
            for (int j = 0; j < PER; ++j) if (c0 + j == bi) { sv = s[j]; sel[j] = -3.0e38f; }
            sv = __shfl_sync(0xffffffffu, sv, bi / PER);
            tot += sv;
            if (lane == 0) { idx[row * K + k] = bi; ssel[row * K + k] = sv; }
        }
        if (lane == 0) ssum[row] = tot;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// SwiGLU on expert rows, for a GPU where the grouped product does not do it (FastModel, moe_backend "torch"):
// H [R, 2h] interleaved (gate even, up odd)  ->  A [R, h] = silu(gate) * up.
// ---------------------------------------------------------------------------------------------------------------
template <int PER>
__global__ void swiglu_k(const bf16* __restrict__ H, bf16* __restrict__ A, long long R, int rpw) {
    const int h = PER * 32;
    constexpr int HV = VecOf<2 * PER>::v / 2;     // the [R, h] rows in the layout of H's pairs: unit j of this lane is
                                                  // the pair (2j, 2j + 1) it holds of H (Lay<PER> differs at h = 512)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long row0 = ((long long)blockIdx.x * wpb + warp) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= R) return;
        float hv[2 * PER], a[PER];
        load_bf<2 * PER>(H + row * (2 * h), lane, hv);
        for (int j = 0; j < PER; ++j) {
            const float g = hv[2 * j];
            a[j] = g / (1.0f + __expf(-g)) * hv[2 * j + 1];
        }
        store_bf<PER, HV>(A + row * h, lane, a);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// SwiGLU backward on expert rows. H [R, 2h] interleaved (gate even, up odd), DA [R, h], GATE [R] fp32.
//   DH = gate_r * dSwiGLU(H) * DA,  AG = gate_r * silu(g) * u,  DG[r] = <silu(g) * u, DA>
// ---------------------------------------------------------------------------------------------------------------
template <int PER>
__global__ void dswiglu_k(const bf16* __restrict__ H, const bf16* __restrict__ DA, const float* __restrict__ gate_p,
                          bf16* __restrict__ DH, bf16* __restrict__ AG, float* __restrict__ DG, long long R, int rpw) {
    const int h = PER * 32;
    constexpr int HV = VecOf<2 * PER>::v / 2;     // as in swiglu_k
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long row0 = ((long long)blockIdx.x * wpb + warp) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= R) return;
        float hv[2 * PER], da[PER], ag[PER];
        load_bf<2 * PER>(H + row * (2 * h), lane, hv);      // pairs (gate, up) of this lane's units
        load_bf<PER, HV>(DA + row * h, lane, da);
        const float gate = gate_p[row];
        float dg = 0.f;
        for (int j = 0; j < PER; ++j) {
            const float g = hv[2 * j], u = hv[2 * j + 1];
            const float sg = 1.0f / (1.0f + __expf(-g));
            const float silu = g * sg, post = silu * u;
            dg += post * da[j];
            const float dag = da[j] * gate;
            hv[2 * j] = dag * u * (sg + silu * (1.0f - sg));
            hv[2 * j + 1] = dag * silu;
            ag[j] = post * gate;
        }
        store_bf<2 * PER>(DH + row * (2 * h), lane, hv);
        store_bf<PER, HV>(AG + row * h, lane, ag);
        dg = warp_sum(dg);
        if (lane == 0) DG[row] = dg;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Cross-entropy on bf16 logits with fp32 arithmetic; one 256-thread block per row, the row stays in registers.
// Overwrites the logits with softmax - onehot and writes the per-row loss. Thread tid owns, for each vector i,
// the VEC columns starting at (i * 256 + tid) * VEC, so the block's loads are contiguous.
// ---------------------------------------------------------------------------------------------------------------
template <int VPT>
__global__ void ce_k(bf16* __restrict__ logits, const long long* __restrict__ tgt, float* __restrict__ loss, int V) {
    __shared__ float red[32];
    const int VEC = (VPT % 8 == 0) ? 8 : 4, NV = VPT / VEC;
    const long long row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    bf16* rowp = logits + row * V;
    unsigned int raw[VPT / 2];
    for (int i = 0; i < NV; ++i) {
        const bf16* p = rowp + (i * 256 + tid) * VEC;
        if (VEC == 8) {
            uint4 x = *reinterpret_cast<const uint4*>(p);
            raw[4 * i] = x.x; raw[4 * i + 1] = x.y; raw[4 * i + 2] = x.z; raw[4 * i + 3] = x.w;
        } else {
            uint2 x = *reinterpret_cast<const uint2*>(p);
            raw[2 * i] = x.x; raw[2 * i + 1] = x.y;
        }
    }
    float m = -3.0e38f;
    for (int j = 0; j < VPT; ++j) m = fmaxf(m, raw_get(raw, j));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nw; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = 0; j < VPT; ++j) sum += __expf(raw_get(raw, j) - m);
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.f;
    for (int w = 0; w < nw; ++w) sum += red[w];
    const int t = (int)tgt[row];
    const int tj = ((t / VEC) % 256 == tid) ? (t / (VEC * 256)) * VEC + (t % VEC) : -1;   // target's slot in this thread
    const float inv = 1.0f / sum;
    for (int c = 0; c < VPT / 2; ++c) {
        float a = __expf(raw_get(raw, 2 * c) - m) * inv, b = __expf(raw_get(raw, 2 * c + 1) - m) * inv;
        if (tj == 2 * c) { loss[row] = m + __logf(sum) - raw_get(raw, 2 * c); a -= 1.0f; }
        if (tj == 2 * c + 1) { loss[row] = m + __logf(sum) - raw_get(raw, 2 * c + 1); b -= 1.0f; }
        raw[c] = f2bf(a) | (f2bf(b) << 16);
    }
    for (int i = 0; i < NV; ++i) {
        bf16* p = rowp + (i * 256 + tid) * VEC;
        if (VEC == 8) {
            uint4 x; x.x = raw[4 * i]; x.y = raw[4 * i + 1]; x.z = raw[4 * i + 2]; x.w = raw[4 * i + 3];
            *reinterpret_cast<uint4*>(p) = x;
        } else {
            uint2 x; x.x = raw[2 * i]; x.y = raw[2 * i + 1];
            *reinterpret_cast<uint2*>(p) = x;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host entry points (default stream = PyTorch's current stream).
// ---------------------------------------------------------------------------------------------------------------
static inline int grid_for(long long rows, int rpw, int wpb) { return (int)((rows + (long long)rpw * wpb - 1) / ((long long)rpw * wpb)); }
#define CHECK() { cudaError_t e = cudaGetLastError(); return (int)e; }
static int g_wpb = 8;      // warps per block for the mix kernels

extern "C" {

void moek_set_wpb(int w) { g_wpb = w; }

#define FWD_CASE(P, s) case s: mix_fwd_k<P, s><<<grid, block>>>(trunk, sl, wg, gain, out, alpha, rs, lg, rh, N, eps, rpw, vn); break;
#define BWD_CASE(P, s) case s: mix_bwd_k<P, s><<<grid, block, 2 * 32 * (P) * 4 * wpb>>>(trunk, sl, gsl, du, wg, gain, alpha, rs, lg, rh, pg, pw, N, scale, rpw, store, vn); break;
#define BWD2_CASE(P, s) case s: { \
        constexpr int wb = Mix2<s>::bytes; \
        const int w2 = wpb < 200000 / wb ? wpb : 200000 / wb; \
        static bool attr = false; \
        if (!attr) { cudaFuncSetAttribute(mix_bwd2_k<s>, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000); attr = true; } \
        mix_bwd2_k<s><<<dim3(grid_for(N, rpw, w2)), dim3(32 * w2), w2 * wb>>>(trunk, sl, gsl, du, wg, gain, alpha, rs, lg, rh, pg, pw, N, scale, rpw, store, vn); \
        break; }
#define ALL_S(M, P) M(P, 1) M(P, 2) M(P, 3) M(P, 4) M(P, 5) M(P, 6) M(P, 7) M(P, 8) M(P, 9) M(P, 10) M(P, 11) M(P, 12) M(P, 13)
#define ALL_S17(M, P) ALL_S(M, P) M(P, 14) M(P, 15) M(P, 16) M(P, 17)
#define FWD3_CASE(P, s) case s: mix_fwd3_k<P, s, 4><<<dim3(grid_for(N, rpw, MIX3_GPB)), dim3(32 * 4 * MIX3_GPB)>>>(trunk, sl, wg, gain, out, alpha, rs, lg, rh, N, eps, rpw, vn); break;
#define FWD5_CASE(P, s) case s: mix_fwd3_k<P, s, 5, 1><<<dim3(grid_for(N, rpw, 1)), dim3(32 * 5)>>>(trunk, sl, wg, gain, out, alpha, rs, lg, rh, N, eps, rpw, vn); break;
#define BWD5_CASE(P, s) case s: mix_bwd3_k<P, s, 5, 1><<<dim3(grid_for(N, rpw, 1)), dim3(32 * 5)>>>(trunk, sl, gsl, du, wg, gain, alpha, rs, lg, rh, pg, pw, N, scale, rpw, store, vn); break;
#define BWD3_CASE(P, s) case s: mix_bwd3_k<P, s, 4><<<dim3(grid_for(N, rpw, MIX3_GPB)), dim3(32 * 4 * MIX3_GPB)>>>(trunk, sl, gsl, du, wg, gain, alpha, rs, lg, rh, pg, pw, N, scale, rpw, store, vn); break;
// d 1,024: depth mixes of at least this many sources use the kernels of four warps per row (29 Nov, 32,768 rows: forward
// at 5 sources 0.126 ms one warp per row against 0.149, at 9 0.375 against 0.240; backward at 5 0.807 against 0.638, at
// 9 1.178 against 0.990; scripts/check_mix.py time)
static int g_split_fwd = 8, g_split_bwd = 1;

void moek_set_split(int f, int b) { g_split_fwd = f; g_split_bwd = b; }

int moek_mix_fwd(const bf16* trunk, const long long* slots, int S, const float* wg, const float* gain, bf16* out,
                 float* alpha, float* rs, float* lg, float* rh, int N, int d, float eps, int rpw, int vn) {
    Slots sl; for (int i = 0; i < MIX_MAX; ++i) sl.s[i] = i < S ? slots[i] : 0;
    const int wpb = g_wpb;
    dim3 grid(grid_for(N, rpw, wpb)), block(32 * wpb);
    if (d == 768) { switch (S) { ALL_S(FWD_CASE, 24) default: return -2; } }
    else if (d == 1024 && S >= g_split_fwd) { switch (S) { ALL_S17(FWD3_CASE, 8) default: return -2; } }
    else if (d == 1024) { switch (S) { ALL_S(FWD_CASE, 32) default: return -2; } }
    else if (d == 1280) { switch (S) { ALL_S17(FWD5_CASE, 8) default: return -2; } }    // (22 Dec 2026: 20 layers; five warps per row)
    else if (d == 128) { switch (S) { ALL_S17(FWD_CASE, 4) default: return -2; } }
    else return -1;
    CHECK();
}

int moek_mix_bwd(bf16* trunk, const long long* slots, const long long* gslots, int S, const bf16* du, const float* wg,
                 const float* gain, const float* alpha, const float* rs, const float* lg, const float* rh, float* pg,
                 float* pw, int N, int d, float scale, int rpw, int store, int vn) {
    Slots sl, gsl;
    for (int i = 0; i < MIX_MAX; ++i) { sl.s[i] = i < S ? slots[i] : 0; gsl.s[i] = i < S ? gslots[i] : 0; }
    const int wpb = g_wpb;
    dim3 grid(grid_for(N, rpw, wpb)), block(32 * wpb);
    if (d == 768) { switch (S) { ALL_S(BWD_CASE, 24) default: return -2; } }
    else if (d == 1024 && S >= g_split_bwd) { switch (S) { ALL_S17(BWD3_CASE, 8) default: return -2; } }
    else if (d == 1024) {              // mix_bwd2_k: as many warps per block as fit 200 KB of shared memory, at most g_wpb
        switch (S) { ALL_S(BWD2_CASE, 0) default: return -2; }   // (0.4% faster steps than mix_bwd_k, the same results; 29 Nov)
    }
    else if (d == 1280) { switch (S) { ALL_S17(BWD5_CASE, 8) default: return -2; } }
    else if (d == 128) { switch (S) { ALL_S17(BWD_CASE, 4) default: return -2; } }
    else return -1;
    CHECK();
}

int moek_route(const float* logit, const float* bias, int* idx, float* ssel, float* ssum, int N, int E, int K, int rpw, int pieces) {
    const int wpb = 8;
    dim3 grid(grid_for(N, rpw, wpb)), block(32 * wpb);
    // a lane owns PER experts, so a kernel instance covers up to 32 * PER of them
    if (E <= 32) route_k<1><<<grid, block>>>(logit, bias, idx, ssel, ssum, N, E, K, rpw, pieces);
    else if (E <= 64) route_k<2><<<grid, block>>>(logit, bias, idx, ssel, ssum, N, E, K, rpw, pieces);
    else if (E <= 128) route_k<4><<<grid, block>>>(logit, bias, idx, ssel, ssum, N, E, K, rpw, pieces);
    else if (E <= 256) route_k<8><<<grid, block>>>(logit, bias, idx, ssel, ssum, N, E, K, rpw, pieces);
    else return -1;
    CHECK();
}

int moek_swiglu(const bf16* H, bf16* A, long long R, int h, int rpw) {
    const int wpb = 8;
    dim3 grid(grid_for(R, rpw, wpb)), block(32 * wpb);
    if (h == 384) swiglu_k<12><<<grid, block>>>(H, A, R, rpw);
    else if (h == 512) swiglu_k<16><<<grid, block>>>(H, A, R, rpw);
    else if (h == 256) swiglu_k<8><<<grid, block>>>(H, A, R, rpw);
    else if (h == 320) swiglu_k<10><<<grid, block>>>(H, A, R, rpw);
    else if (h == 64) swiglu_k<2><<<grid, block>>>(H, A, R, rpw);
    else return -1;
    CHECK();
}

int moek_dswiglu(const bf16* H, const bf16* DA, const float* gate, bf16* DH, bf16* AG, float* DG, long long R, int h, int rpw) {
    const int wpb = 8;
    dim3 grid(grid_for(R, rpw, wpb)), block(32 * wpb);
    if (h == 384) dswiglu_k<12><<<grid, block>>>(H, DA, gate, DH, AG, DG, R, rpw);
    else if (h == 512) dswiglu_k<16><<<grid, block>>>(H, DA, gate, DH, AG, DG, R, rpw);
    else if (h == 256) dswiglu_k<8><<<grid, block>>>(H, DA, gate, DH, AG, DG, R, rpw);
    else if (h == 320) dswiglu_k<10><<<grid, block>>>(H, DA, gate, DH, AG, DG, R, rpw);
    else if (h == 64) dswiglu_k<2><<<grid, block>>>(H, DA, gate, DH, AG, DG, R, rpw);
    else return -1;
    CHECK();
}

int moek_ce(bf16* logits, const long long* tgt, float* loss, int N, int V) {
    dim3 grid(N), block(256);
    if (V == 32768) ce_k<128><<<grid, block>>>(logits, tgt, loss, V);
    else if (V == 16384) ce_k<64><<<grid, block>>>(logits, tgt, loss, V);
    else if (V == 1024) ce_k<4><<<grid, block>>>(logits, tgt, loss, V);
    else return -1;
    CHECK();
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Query-side value gate of a grouped-query attention layer: every head's attention output times its gate.
//   O [N, d] bf16, QG [N, heads] fp32 (the gates)  ->  OUT = O * gate of its head
// and its gradient: DOH [N, d] (the gradient of OUT)  ->  DO = DOH * gate,  DL [N, heads] = <DOH, O> gate (1 - gate),
// the gradient of the gates' logits. A head is D / VEC lanes of one block of the row (Lay).
// ---------------------------------------------------------------------------------------------------------------
template <int PER>
__global__ void hgate_fwd_k(const bf16* __restrict__ O, const float* __restrict__ QG, bf16* __restrict__ OUT, int N, int D, int rpw) {
    const int d = PER * 32, GL = D / Lay<PER>::VEC, H = d / D;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long row0 = ((long long)blockIdx.x * wpb + warp) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) return;
        float v[PER];
        load_bf<PER>(O + row * d, lane, v);
        for (int b = 0; b < Lay<PER>::NV; ++b) {
            const float gq = QG[row * H + b * (32 / GL) + lane / GL];
            for (int c = 0; c < Lay<PER>::VEC; ++c) v[b * Lay<PER>::VEC + c] *= gq;
        }
        store_bf<PER>(OUT + row * d, lane, v);
    }
}

template <int PER>
__global__ void hgate_bwd_k(const bf16* __restrict__ DOH, const bf16* __restrict__ O, const float* __restrict__ QG,
                            bf16* __restrict__ DO, float* __restrict__ DL, int N, int D, int rpw) {
    const int d = PER * 32, GL = D / Lay<PER>::VEC, H = d / D;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const long long row0 = ((long long)blockIdx.x * wpb + warp) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const long long row = row0 + r;
        if (row >= N) return;
        float dv[PER], v[PER];
        load_bf<PER>(DOH + row * d, lane, dv);
        load_bf<PER>(O + row * d, lane, v);
        for (int b = 0; b < Lay<PER>::NV; ++b) {
            const int head = b * (32 / GL) + lane / GL;
            const float gq = QG[row * H + head];
            float dot = 0.f;
            for (int c = 0; c < Lay<PER>::VEC; ++c) { dot += dv[b * Lay<PER>::VEC + c] * v[b * Lay<PER>::VEC + c]; dv[b * Lay<PER>::VEC + c] *= gq; }
            for (int o = GL >> 1; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane % GL == 0) DL[row * H + head] = dot * gq * (1.f - gq);
        }
        store_bf<PER>(DO + row * d, lane, dv);
    }
}

extern "C" {

int moek_hgate(const bf16* O, const float* QG, bf16* OUT, int N, int d, int D, int rpw) {
    dim3 grid(grid_for(N, rpw, 8)), block(256);
    if (d == 768) hgate_fwd_k<24><<<grid, block>>>(O, QG, OUT, N, D, rpw);
    else if (d == 1024) hgate_fwd_k<32><<<grid, block>>>(O, QG, OUT, N, D, rpw);
    else if (d == 1280) hgate_fwd_k<40><<<grid, block>>>(O, QG, OUT, N, D, rpw);
    else if (d == 128) hgate_fwd_k<4><<<grid, block>>>(O, QG, OUT, N, D, rpw);
    else return -1;
    CHECK();
}

int moek_hgate_bwd(const bf16* DOH, const bf16* O, const float* QG, bf16* DO, float* DL, int N, int d, int D, int rpw) {
    dim3 grid(grid_for(N, rpw, 8)), block(256);
    if (d == 768) hgate_bwd_k<24><<<grid, block>>>(DOH, O, QG, DO, DL, N, D, rpw);
    else if (d == 1024) hgate_bwd_k<32><<<grid, block>>>(DOH, O, QG, DO, DL, N, D, rpw);
    else if (d == 1280) hgate_bwd_k<40><<<grid, block>>>(DOH, O, QG, DO, DL, N, D, rpw);
    else if (d == 128) hgate_bwd_k<4><<<grid, block>>>(DOH, O, QG, DO, DL, N, D, rpw);
    else return -1;
    CHECK();
}

}  // extern "C"

#include "kda.cu"
