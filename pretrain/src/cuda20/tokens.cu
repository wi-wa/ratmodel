#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace tokens {
using bf = unsigned short;
__device__ __forceinline__ unsigned pack(float lo, float hi) {
    unsigned out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}
__device__ __forceinline__ float unpack(unsigned x, int i) {
    return __uint_as_float(i & 1 ? x & 0xffff0000u : x << 16);
}
__device__ __forceinline__ float sum(float x) {
#pragma unroll
    for (int s = 16; s; s >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, s);
    return x;
}

// Each of the 256 experts occurs at most once among a token's top 8.
// A 128-token tile therefore only needs 128 bits per expert. The population
// count below an assignment gives its stable local rank, in original token order.
constexpr int E = 256, K = 8, tile = 128;
__global__ void rank_k(const int *__restrict__ idx, int *__restrict__ rank, int *__restrict__ hist, int N) {
    __shared__ unsigned seen[4][E];
    int lane = threadIdx.x;
    int base = blockIdx.x * tile * K;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        seen[i][lane] = 0;
    __syncthreads();
    int keys[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int p = base + i * E + lane;
        keys[i] = p < N * K ? idx[p] : -1;
        if (keys[i] >= 0)
            atomicOr(&seen[i][keys[i]], 1u << (lane / K));
    }
    __syncthreads();
    int count = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        count += __popc(seen[i][lane]);
        int p = base + i * E + lane, key = keys[i];
        if (key >= 0) {
            int r = __popc(seen[i][key] & ((1u << (lane / K)) - 1));
#pragma unroll
            for (int j = 0; j < i; ++j)
                r += __popc(seen[j][key]);
            rank[p] = r;
        }
    }
    hist[blockIdx.x * E + lane] = count;
}

__device__ __forceinline__ int warp_incl(int n, int lane) {
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int m = __shfl_up_sync(0xffffffffu, n, i);
        if (lane >= i)
            n += m;
    }
    return n;
}
__device__ __forceinline__ int block_excl(int n, int *part, int &total) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int s = warp_incl(n, lane);
    if (lane == 31)
        part[warp + 1] = s;
    if (t == 0)
        part[0] = 0;
    __syncthreads();
    if (warp == 0) {
        int x = warp_incl(lane < 8 ? part[lane + 1] : 0, lane);
        if (lane < 8)
            part[lane + 1] = x;
    }
    __syncthreads();
    total = part[8];
    return s - n + part[warp];
}
__global__ void prefix_k(int *hist, int *counts, int tiles) {
    __shared__ int part[9];
    int i = threadIdx.x, e = blockIdx.x;
    int acc = 0;
    for (int m = 0; m < tiles; m += 256) {
        int j = (m + i) * E + e;
        int total, x = block_excl(m + i < tiles ? hist[j] : 0, part, total);
        if (m + i < tiles)
            hist[j] = acc + x;
        acc += total;
        __syncthreads();
    }
    if (i == 0)
        counts[e] = acc;
}
__global__ void counts_k(const int *counts, int *cu, long long *step_counts) {
    __shared__ int part[9];
    int t = threadIdx.x, total;
    int x = counts[t];
    cu[t] = block_excl(x, part, total);
    if (t == 0)
        cu[E] = total;
    step_counts[t] += x;
}
__global__ void permute_k(const int *idx, const int *rank, const int *hist, const int *cu, const float *scores,
                          const float *sums, float *gates, float *gate_rows, int *tok, int *rows, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * N)
        return;
    int e = idx[i];
    int y = cu[e] + hist[i / (K * tile) * E + e] + rank[i];
    float w = scores[i] / sums[i / K];
    tok[y] = i / K;
    rows[i] = y;
    gates[i] = w;
    gate_rows[y] = w;
}
// Four tokens per warp. The dense logit cotangent has already been cleared.
__global__ void gate_bwd_k(const int *idx, const int *rows, const float *dg, const float *scores, const float *gates,
                           const float *sums, bf *out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * N)
        return;
    float x = dg[rows[i]], p = scores[i];
    float s = x * gates[i];
    unsigned mask = __activemask();
#pragma unroll
    for (int j = 1; j < 8; j <<= 1)
        s += __shfl_xor_sync(mask, s, j, 8);
    float ds = (x - s) / sums[i / K];
    float dl = ds * p * (1.f - p);
    out[(i / K) * E + idx[i]] = pack(dl, 0.f);
}

// Match the FP32 log-softmax path's partition of the vocabulary and
// reduction order. Logits are no longer needed once each block has loaded
// its row. Ignore masked targets. The gradient includes the MTP weight.
__global__ void __launch_bounds__(1024) mtp_ce_k(bf *data, const long long *target, float *loss, float wt) {
    constexpr int Threads = 1024, VEC = 4;
    constexpr int V = 32768, group = V / Threads / VEC;
    const int row = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    long long off = (long long)row * V;
    const int id = target[row];
    __shared__ float red[32];
    unsigned bits[group][VEC / 2];
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < group; ++i) {
        auto p = (const unsigned *)(data + off + (t + i * Threads) * VEC);
#pragma unroll
        for (int j = 0; j < VEC / 2; ++j) {
            auto b = bits[i][j] = p[j];
            mx = fmaxf(mx, unpack(b, 0));
            mx = fmaxf(mx, unpack(b, 1));
        }
    }
#pragma unroll
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, i));
    if (lane == 0)
        red[warp] = mx;
    __syncthreads();
    mx = lane < Threads / 32 ? red[lane] : -CUDART_INF_F;
#pragma unroll
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, i));
    __syncthreads();
    float x = 0;
#pragma unroll
    for (int i = 0; i < group; ++i) {
#pragma unroll
        for (int j = 0; j < VEC; ++j)
            x += expf(unpack(bits[i][j / 2], j) - mx);
    }
    x = sum(x);
    if (lane == 0)
        red[warp] = x;
    __syncthreads();
    x = sum(red[lane]);
    const float a = logf(x);
    if (t == 0) {
        loss[row] = id < 0 ? 0.f : a - (unpack(data[off + id], 0) - mx);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < group; ++i) {
        int idx = (i * Threads + t) * VEC;
        unsigned *p = (unsigned *)(data + off + idx);
#pragma unroll
        for (int j = 0; j < VEC; j += 2) {
            float r[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                float s = unpack(bits[i][j / 2], k) - mx - a;
                r[k] = id < 0 ? 0.f : expf(s) * wt - (id == idx + j + k ? wt : 0.f);
            }
            p[j / 2] = pack(r[0], r[1]);
        }
    }
}
} // namespace tokens

extern "C" int layout(const int *idx, const float *scores, const float *sums, long long *counts, float *gates,
                      float *gate_rows, int *tok, int *rows, int *cu, int *buf, int N, cudaStream_t s) {
    int nt = (N + tokens::tile - 1) / tokens::tile;
    int *hist = buf + N * 8, *cnt = hist + nt * 256;
    tokens::rank_k<<<nt, 256, 0, s>>>(idx, buf, hist, N);
    tokens::prefix_k<<<256, 256, 0, s>>>(hist, cnt, nt);
    tokens::counts_k<<<1, 256, 0, s>>>(cnt, cu, counts);
    tokens::permute_k<<<(8 * N + 255) / 256, 256, 0, s>>>(idx, buf, hist, cu, scores, sums, gates, gate_rows, tok, rows,
                                                          N);
    return cudaGetLastError();
}
extern "C" int gate_bwd(const int *idx, const int *rows, const float *dg, const float *scores, const float *gates,
                        const float *sums, tokens::bf *out, int N, cudaStream_t s) {
    tokens::gate_bwd_k<<<(N * 8 + 255) / 256, 256, 0, s>>>(idx, rows, dg, scores, gates, sums, out, N);
    return cudaGetLastError();
}
extern "C" int mtp_ce(tokens::bf *logits, const long long *tgt, float *loss, float weight, int N, cudaStream_t s) {
    tokens::mtp_ce_k<<<N, 1024, 0, s>>>(logits, tgt, loss, weight);
    return cudaGetLastError();
}

#include <cuda_runtime.h>
#include <limits.h>
// Scores retain all 32 bits. An integer warp max and a separate minimum
// over tied expert indices are equivalent to the stable argmax.
namespace routing {
__device__ __forceinline__ int key(float z) {
    int x = __float_as_int(z);
    return (z == 0) ? 0 : x ^ ((x >> 31) & 0x7fffffff);
}
template <int W, int R>
__global__ void router(const float *__restrict__ logits, const float *__restrict__ bias, int *__restrict__ idx,
                       float *__restrict__ sel, float *__restrict__ ssum, int n) {
    int lane = threadIdx.x % 32;
    int base = (blockIdx.x * W + threadIdx.x / 32) * R;
    float bv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        bv[j] = bias[lane * 8 + j];
    for (int row = base; row < base + R; ++row) {
        if (row >= n)
            return;
        float s[8];
        int p[8];
        const float *lp = logits + row * 768;
        float4 a[3][2];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                a[c][i] = reinterpret_cast<const float4 *>(lp + c * 256)[lane * 2 + i];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto read = [&](int i) { return reinterpret_cast<float *>(a[i])[j]; };
            float v = (read(0) + read(1)) + read(2);
            s[j] = 1.f / (1.f + expf(-v));
            p[j] = key(s[j] + bv[j]);
        }
        float total = 0;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            int id;
            int m = max(max(max(p[0], p[1]), max(p[2], p[3])), max(max(p[4], p[5]), max(p[6], p[7])));
            int top = __reduce_max_sync(0xffffffffu, m);
            int select = 256;
#pragma unroll
            for (int j = 7; j >= 0; --j)
                if (p[j] == top)
                    select = lane * 8 + j;
            id = __reduce_min_sync(0xffffffffu, select);
            float z = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int e = lane * 8 + j;
                if (e == id) {
                    z = s[j];
                    p[j] = INT_MIN;
                }
            }
            float selected = __shfl_sync(0xffffffffu, z, id / 8);
            if (lane == it) {
                idx[row * 8 + it] = id;
                sel[row * 8 + it] = selected;
            }
            total += selected;
        }
        if (!lane)
            ssum[row] = total;
    }
}
} // namespace routing
extern "C" int top8(const float *lp, const float *bias, int *idx, float *scores, float *sum, int n, cudaStream_t s) {

    routing::router<4, 2><<<(n + 7) / 8, 128, 0, s>>>(lp, bias, idx, scores, sum, n);
    return cudaGetLastError();
}

__global__ void hmul_k(const uint4 *__restrict__ o, const float *__restrict__ g, uint4 *__restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto cv = [](unsigned v, float scale) {
        float x = __uint_as_float(v << 16) * scale, y = __uint_as_float(v & 0xffff0000u) * scale;
        unsigned z;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(z) : "f"(y), "f"(x));
        return z;
    };
    uint4 t = o[i];
    float z = g[i / 16];
    out[i] = make_uint4(cv(t.x, z), cv(t.y, z), cv(t.z, z), cv(t.w, z));
}
extern "C" int hmul(const uint4 *o, const float *g, uint4 *out, int n, cudaStream_t s) {
    hmul_k<<<(n + 255) / 256, 256, 0, s>>>(o, g, out, n);
    return cudaGetLastError();
}

namespace ex {
using bf = unsigned short;
__device__ __forceinline__ float lo(unsigned a) { return __uint_as_float(a << 16); }
__device__ __forceinline__ float hi(unsigned a) { return __uint_as_float(a & 0xffff0000u); }
__device__ __forceinline__ unsigned pack(float a, float b) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
template <bool use_gates, int VEC>
__global__ void combine(const bf *__restrict__ Y, const int *__restrict__ ROWS, const float *__restrict__ G,
                        const bf *ADD, bf *OUT) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x) / (VEC / 8),
        x = (blockIdx.x * blockDim.x + threadIdx.x) % (VEC / 8) * 8;
    uint4 y[8], a;
    if (ADD)
        a = *reinterpret_cast<const uint4 *>(ADD + t * 1280 + x);
    float g[8];
    int row[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        row[i] = ROWS[8 * t + i];
        if constexpr (use_gates)
            g[i] = G[8 * t + i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        y[i] = *reinterpret_cast<const uint4 *>(Y + row[i] * VEC + x);
    float result[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto get = [&](uint4 v) {
            unsigned q = j < 4 ? (j < 2 ? v.x : v.y) : (j < 6 ? v.z : v.w);
            return j & 1 ? hi(q) : lo(q);
        };
        float p[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float z = get(y[i]);
            p[i] = use_gates ? __fmul_rn(g[i], z) : z;
        }
        // The original generated elementwise kernel rounds the product
        // of one of the first two terms, then FMA-adds the other. Which
        // product is rounded first depends on the feature's parity.
        float z = p[j & 1];
        z = use_gates ? __fmaf_rn(get(y[1 - (j & 1)]), g[1 - (j & 1)], z) : p[0] + p[1];
#pragma unroll
        for (int i = 2; i < 8; ++i)
            z = use_gates ? __fmaf_rn(get(y[i]), g[i], z) : z + p[i];
        result[j] = ADD ? z + get(a) : z;
    }
    *reinterpret_cast<uint4 *>(OUT + t * 1280 + x) = make_uint4(pack(result[0], result[1]), pack(result[2], result[3]),
                                                                pack(result[4], result[5]), pack(result[6], result[7]));
}
} // namespace ex

extern "C" int combine(const ex::bf *y, const int *rows, const float *g, const ex::bf *add, ex::bf *out, int n,
                       cudaStream_t st) {
    if (g)
        ex::combine<true, 1280><<<n, 160, 0, st>>>(y, rows, g, add, out);
    else
        ex::combine<false, 1280><<<n, 160, 0, st>>>(y, rows, nullptr, add, out);
    return cudaGetLastError();
}

// Same summation and intrinsic functions as moek_ce for vocab 32,768.
// Save exponentials in registers. The barrier after the sum also ensures
// that all reads of the target value complete before logits are overwritten.
namespace main_head {
using bf = unsigned short;
using ui = unsigned;
__device__ __forceinline__ float high(ui x) { return __uint_as_float(x & 0xffff0000); }
__device__ __forceinline__ float low(ui x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ ui pack(float x, float y) {
    ui out;
    asm volatile("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(out) : "f"(y), "f"(x));
    return out;
}
__device__ __forceinline__ float unpack(uint4 a, int i) {
    ui r = (i & 4) ? (i & 2 ? a.w : a.z) : (i & 2 ? a.y : a.x);
    return (i & 1) ? high(r) : low(r);
}
__global__ void __launch_bounds__(256, 1)
    ce(bf *__restrict__ y, const long long *__restrict__ target, float *__restrict__ loss) {
    int t = threadIdx.x, row = blockIdx.x;
    uint4 *data = reinterpret_cast<uint4 *>(y) + row * 4096 + t;
    long long id = target[row];
    if (id < 0 || id >= 32768) {
        if (!t)
            loss[row] = CUDART_NAN_F;
        return;
    }
    int gold = int(id);
    uint4 a[16];
    float mx[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        mx[j] = -3.e38f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[i] = data[i * 256];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mx[j] = fmaxf(mx[j], unpack(a[i], j));
    }
    __shared__ float tmp[8];
    float m = mx[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
        m = fmaxf(m, mx[i]);
#pragma unroll
    for (int i = 16; i; i >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if (t % 32 == 0)
        tmp[t / 32] = m;
    __syncthreads();
    m = tmp[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
        m = fmaxf(m, tmp[i]);
    __syncthreads();
    float value = __uint_as_float(ui(((volatile bf *)y)[row * 32768 + gold]) << 16);
    int tj = (gold / 8 % 256 == t) ? (gold / 2048) * 8 + gold % 8 : -1;
    float sum = 0.f;
    float vals[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) {
        float v = __expf(unpack(a[i / 8], i % 8) - m);
        vals[i] = v;
        sum += v;
    }
#pragma unroll
    for (int i = 16; i; i /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, i);
    if (t % 32 == 0)
        tmp[t / 32] = sum;
    __syncthreads();
    sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sum += tmp[i];
    const float inv = 1.f / sum;
    if (t == 0)
        loss[row] = m + __logf(sum) - value;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        ui d[4];
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            float x[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                int s = i * 8 + j + k;
                float e = vals[s];
                x[k] = __fmul_rn(e, inv) - (s == tj ? 1.f : 0.f);
            }
            d[j / 2] = pack(x[0], x[1]);
        }
        data[i * 256] = make_uint4(d[0], d[1], d[2], d[3]);
    }
}
} // namespace main_head
extern "C" int main_ce(unsigned short *out, const long long *t, float *loss, int n, cudaStream_t s) {
    main_head::ce<<<n, 256, 0, s>>>(out, t, loss);
    return cudaGetLastError();
}

// The MTP head differentiates the embedding in 4096-token slices. For each
// slice map its distinct target words to distinct positions inside the slice.
// The embedding backward sees the original rows in their original order.
namespace mtp {
__global__ void first(const long long *tokens, int *map, int n, int stride) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        long long word = tokens[i];
        if (word < 0 || word >= 32768)
            return;
        atomicMin(map + word * stride + i / 4096, i);
    }
}
__global__ void ids(const long long *tokens, const int *map, long long *new_ids, int n, int stride) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        long long word = tokens[i];
        new_ids[i] = word < 0 || word >= 32768 ? n : map[word * stride + i / 4096];
    }
}
__device__ __forceinline__ unsigned plus(unsigned a, unsigned b) {
    unsigned c;
    asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(c) : "r"(a), "r"(b));
    return c;
}
template <int S> __global__ void gather(const int *__restrict__ map, const uint4 *__restrict__ parts, uint4 *out) {
    int i = blockIdx.x, col = threadIdx.x;
    int row[S];
#pragma unroll
    for (int j = 0; j < S; ++j)
        row[j] = map[i * S + j];
    uint4 raw[S] = {};
#pragma unroll
    for (int j = 0; j < S; ++j)
        if (row[j] < 4096 * S)
            raw[j] = parts[row[j] * 160 + col];
    uint4 sum = raw[0];
#pragma unroll
    for (int j = 1; j < S; ++j) {
        uint4 b = raw[j];
        sum = make_uint4(plus(sum.x, b.x), plus(sum.y, b.y), plus(sum.z, b.z), plus(sum.w, b.w));
    }
    out[i * 160 + col] = sum;
}
} // namespace mtp
extern "C" int map_ids(const long long *tok, int *map, long long *ret, int n, cudaStream_t s) {
    int stride = n / 4096;
    cudaMemsetAsync(map, 1, 32768 * stride * 4, s);
    mtp::first<<<n / 256, 256, 0, s>>>(tok, map, n, stride);
    mtp::ids<<<n / 256, 256, 0, s>>>(tok, map, ret, n, stride);
    return cudaGetLastError();
}
extern "C" int merge(const int *map, const uint4 *src, uint4 *out, int n, cudaStream_t s) {
    switch (n / 4096) {
    case 2:
        mtp::gather<2><<<32768, 160, 0, s>>>(map, src, out);
        break;
    case 4:
        mtp::gather<4><<<32768, 160, 0, s>>>(map, src, out);
        break;
    case 6:
        mtp::gather<6><<<32768, 160, 0, s>>>(map, src, out);
        break;
    case 8:
        mtp::gather<8><<<32768, 160, 0, s>>>(map, src, out);
        break;
    default:
        return -1;
    }
    return cudaGetLastError();
}
