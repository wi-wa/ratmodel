// Exact forward read, reverse state adjoint and segmented state replay.
// Each consumer warp owns 16 value coordinates across all 128 keys.
// The four warps share each K, KT and Q tile. In the readout they
// apply K and Q to the rounded state with one 64x32 WGMMA per slab. In reverse, 64x128
// WGMMA applies the two rank-16 updates in their original order.
#include "kda.cuh"
#include <cuda.h>
namespace kda {
namespace seg {
enum Walk { Read, Adjoint, Restore };

// Register A has the same lane layout as as_left. B is a 128-byte
// swizzled TMA box on either the token axis or the channel axis.
using Wdesc = unsigned long long;
__device__ __forceinline__ Wdesc descr(const bf16 *ptr, int trans) {
    return (1ull << 62) | (64ull << 32) | ((trans ? 128ull : 1ull) << 16) | (__cvta_generic_to_shared(ptr) >> 4);
}
__device__ __forceinline__ void before() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void after() {
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
template <int D> __device__ __forceinline__ void guard(float (&a)[D][4]) {
#pragma unroll
    for (int x = 0; x < D; ++x) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            asm volatile("" : "+f"(a[x][j])::"memory");
    }
}

__device__ __forceinline__ void wg32(float x[][4], const unsigned *a, unsigned long long b, int keep) {
    asm volatile("{ .reg .pred add; setp.ne.s32 add,%21,0;"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},{%16,%17,%18,%19}, %20, add,1,1,0; }"
                 : "+f"(x[0][0]), "+f"(x[0][1]), "+f"(x[0][2]), "+f"(x[0][3]), "+f"(x[1][0]), "+f"(x[1][1]),
                   "+f"(x[1][2]), "+f"(x[1][3]), "+f"(x[2][0]), "+f"(x[2][1]), "+f"(x[2][2]), "+f"(x[2][3]),
                   "+f"(x[3][0]), "+f"(x[3][1]), "+f"(x[3][2]), "+f"(x[3][3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(keep));
}

template <int Tr = 1>
__device__ __forceinline__ void wg128(float x[][4], const unsigned *a, unsigned long long b, int keep) {
    asm volatile("{ .reg .pred add; setp.ne.s32 add,%69,0;"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%"
                 "27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%"
                 "52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67}, %68, add,1,1,%70; }"
                 : "+f"(x[0][0]), "+f"(x[0][1]), "+f"(x[0][2]), "+f"(x[0][3]), "+f"(x[1][0]), "+f"(x[1][1]),
                   "+f"(x[1][2]), "+f"(x[1][3]), "+f"(x[2][0]), "+f"(x[2][1]), "+f"(x[2][2]), "+f"(x[2][3]),
                   "+f"(x[3][0]), "+f"(x[3][1]), "+f"(x[3][2]), "+f"(x[3][3]), "+f"(x[4][0]), "+f"(x[4][1]),
                   "+f"(x[4][2]), "+f"(x[4][3]), "+f"(x[5][0]), "+f"(x[5][1]), "+f"(x[5][2]), "+f"(x[5][3]),
                   "+f"(x[6][0]), "+f"(x[6][1]), "+f"(x[6][2]), "+f"(x[6][3]), "+f"(x[7][0]), "+f"(x[7][1]),
                   "+f"(x[7][2]), "+f"(x[7][3]), "+f"(x[8][0]), "+f"(x[8][1]), "+f"(x[8][2]), "+f"(x[8][3]),
                   "+f"(x[9][0]), "+f"(x[9][1]), "+f"(x[9][2]), "+f"(x[9][3]), "+f"(x[10][0]), "+f"(x[10][1]),
                   "+f"(x[10][2]), "+f"(x[10][3]), "+f"(x[11][0]), "+f"(x[11][1]), "+f"(x[11][2]), "+f"(x[11][3]),
                   "+f"(x[12][0]), "+f"(x[12][1]), "+f"(x[12][2]), "+f"(x[12][3]), "+f"(x[13][0]), "+f"(x[13][1]),
                   "+f"(x[13][2]), "+f"(x[13][3]), "+f"(x[14][0]), "+f"(x[14][1]), "+f"(x[14][2]), "+f"(x[14][3]),
                   "+f"(x[15][0]), "+f"(x[15][1]), "+f"(x[15][2]), "+f"(x[15][3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(keep), "n"(Tr));
}

using ui = unsigned int;
using u64 = unsigned long long;
__device__ __forceinline__ ui sm(const void *ptr) { return __cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void expect(ui bar, int n) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void wait(ui bar, int phase) {
    asm volatile("{ .reg .pred q; W: mbarrier.try_wait.parity.shared::cta.b64 q,[%0],%1; @!q bra W; }" ::"r"(bar),
                 "r"(phase)
                 : "memory");
}
__device__ __forceinline__ void bulk(bf16 *base, const bf16 *src, ui bar, int n) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(sm(base)),
        "l"(src), "r"(n), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void tile2D(bf16 *base, const CUtensorMap *map, ui bar, int row, int z) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];" ::"r"(
            sm(base)),
        "l"(map), "r"(row), "r"(z), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void signal(ui bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

template <Walk R, int P> struct alignas(1024) Data {
    struct alignas(1024) Packet {
        // The forward product reads two adjacent 16x64 boxes
        // (K, Q) for each 64-key half. Reverse uses K and Q separately.
        bf16 k[R == Read ? 2 * M : M], t[M], v[M / 2], mat[512];
        float decay[D];
        bf16 q[R == Adjoint ? M : 1];
    } frames[P];
    u64 full[P], empty[P];
};
template <Walk R, typename Tile>
__device__ __forceinline__ void transition(Tile &f, float (&s)[16][4], int lane, int slab) {
    const int g = lane / 4, t = lane % 4;
    unsigned va[4];
    tile<true, true, true>(va, f.v, slab % 4, lane);
    float r[2][4] = {}, out[2][4] = {};
    unsigned write[4], read[4];
    if constexpr (R == Read) {
        unsigned regs[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            as_left(regs[i], s[2 * i], s[2 * i + 1]);
        auto bk = descr(f.k, 0);
        float both[4][4] = {};
        before();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = (i / 4) * 256 + (i % 4) * 2;
            wg32(both, regs[i], bk + idx, i);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        // Load the two inner 16x16 matrices while the projections run.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            write[i] = word(f.mat + 256, 16, (i / 2) * 8 + g, 2 * t + (i % 2) * 8);
            read[i] = word(f.mat, 16, (i / 2) * 8 + g, 2 * t + (i % 2) * 8);
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        guard(both);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 4; ++i) {
                r[j][i] = both[j][i];
                out[j][i] = both[j + 2][i];
            }
    } else {
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            if constexpr (R == Adjoint) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    for (int i = 0; i < 4; ++i) {
                        int n = 2 * x + j;
                        s[n][i] *= f.decay[8 * n + 2 * t + (i & 1)];
                    }
            }
            unsigned a[4], b[4];
            as_left(a, s[2 * x], s[2 * x + 1]);
            tile<false, false, true>(b, R == Adjoint ? f.t : f.k, x, lane);
            mma(r[0], a, b[0], b[1]);
            mma(r[1], a, b[2], b[3]);
        }
    }
    if constexpr (R == Adjoint) {
        inner_t(r, va, f.mat, g, t);
    } else {
#pragma unroll
        for (int m = 0; m < 2; ++m)
            for (int i = 0; i < 4; ++i) {
                unsigned w = va[2 * m + i / 2];
                float v0 = __uint_as_float(i % 2 ? w & 0xffff0000u : w << 16);
                r[m][i] = v0 - r[m][i];
            }
    }
    unsigned a[4], z[4];
    as_left(a, r[0], r[1]);
    float inner[2][4] = {};
    if constexpr (R == Adjoint)
        inner_t(inner, a, f.mat + 256, g, t);
    else if constexpr (R == Read) {
        mma(inner[0], a, write[0], write[1]);
        mma(inner[1], a, write[2], write[3]);
    } else
        small(inner, a, f.mat + 256, g, t);
    as_left(z, inner[0], inner[1]);
    if constexpr (R == Adjoint) {
        store_t<true>(f.v, z, slab % 4, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            z[i] ^= 0x80008000u;
    } else if constexpr (R == Restore) {
        store_t<true>(f.v, z, slab % 4, lane);
    }

    if constexpr (R == Adjoint) {
        guard(s);
        before();
        wg128(s, z, descr(f.k, 1), 1);
        wg128(s, va, descr(f.q, 1), 1);
        after();
        guard(s);
    } else {
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            unsigned b[4];
            tile<true, false, true>(b, f.t, x, lane);
            mma(s[2 * x], z, b[0], b[1]);
            mma(s[2 * x + 1], z, b[2], b[3]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 4; ++i) {
                    int n = 2 * x + j;
                    s[n][i] *= f.decay[8 * n + 2 * t + (i & 1)];
                }
        }
    }
    if constexpr (R == Read) {
        mma(out[0], z, read[0], read[1]);
        mma(out[1], z, read[2], read[3]);
        unsigned oa[4];
        as_left(oa, out[0], out[1]);
        store_t<true>(f.v, oa, slab % 4, lane);
    }
}
// A segment starts from a full fp32 seed. Only the rounded state
// needed by the key-column pass goes into the checkpoint array.
template <Walk R, int P>
__global__ void __launch_bounds__(160)
    mapped(const float *__restrict__ gamc, const bf16 *__restrict__ mats, bf16 *__restrict__ o,
           float4 *__restrict__ seeds, int T, int H, int span, int nseg, uint4 *ck,
           const __grid_constant__ CUtensorMap mq, const __grid_constant__ CUtensorMap mk,
           const __grid_constant__ CUtensorMap mt, const __grid_constant__ CUtensorMap mv) {
    constexpr bool Rev = R == Adjoint;
    constexpr int NW = 4;
    const int chain = blockIdx.x / 2, h = chain % H, W = H * D, NC = T / C;
    const int tid = threadIdx.x, lane = tid % 32, slab = tid / 32 + (blockIdx.x % 2) * NW;
    const int vr = lane / 2, vc = slab * 2 + lane % 2, voff = layout<true>(vr, vc % 8);
    const int base = (chain / H) * T;
    extern __shared__ __align__(1024) unsigned char front_storage[];
    auto &data = *reinterpret_cast<Data<R, P> *>(front_storage);
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < P; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sm(data.full + i)) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sm(data.empty + i)), "n"(NW) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const int part = blockIdx.y;
    const int lo = R == Restore ? part * span : 0;
    const int hi = R == Restore ? min(NC, lo + span) : NC;
    int pos = 0, phase = 0;
    if (tid >= 32 * NW) {
        if (lane)
            return;
        const int sid = blockIdx.x % (8 / NW) * NW;
#pragma unroll 1
        for (int c = Rev ? hi - 1 : lo; Rev ? c >= lo : c < hi; c += Rev ? -1 : 1) {
            if (phase)
                wait(sm(data.empty + pos), (phase - 1) & 1);
            auto &f = data.frames[pos];
            ui bar = sm(data.full + pos);
            int n = base + c * C;
            expect(bar, (R == Restore ? 2 : 3) * 4096 + 1536 + 2048);
            if constexpr (R == Read) {
                tile2D(f.k, &mk, bar, n, 2 * h);
                tile2D(f.k + 1024, &mq, bar, n, 2 * h);
                tile2D(f.k + 2048, &mk, bar, n, 2 * h + 1);
                tile2D(f.k + 3072, &mq, bar, n, 2 * h + 1);
            } else {
                if constexpr (R == Adjoint)
                    tile2D(f.q, &mq, bar, n, 2 * h);
                tile2D(f.k, &mk, bar, n, 2 * h);
            }
            tile2D(f.t, &mt, bar, n, 2 * h);
            tile2D(f.v, &mv, bar, n, 2 * h + sid / 4);
            bulk(f.mat, mats + (chain * NC + c) * 512, bar, 1024);
            bulk((bf16 *)f.decay, (const bf16 *)(gamc + (n / C) * W + h * D), bar, 512);
            if (++pos == P) {
                pos = 0;
                ++phase;
            }
        }
        return;
    }

    float s[16][4] = {};
    if constexpr (R == Restore) {
        if (part) {
            const float4 *in = seeds + boundary(chain, nseg, part - 1, slab, lane);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float4 a = in[j * 32];
                s[j][0] = a.x;
                s[j][1] = a.y;
                s[j][2] = a.z;
                s[j][3] = a.w;
            }
        }
    }
    int edge = Rev ? (nseg - 1) * span : span, index = Rev ? nseg - 2 : 0;
#pragma unroll 1
    for (int c = Rev ? hi - 1 : lo; Rev ? c >= lo : c < hi; c += Rev ? -1 : 1) {
        auto &f = data.frames[pos];
        wait(sm(data.full + pos), phase & 1);
        transition<R>(f, s, lane, slab);
        if constexpr (R == Restore) {
            if (c + 1 < NC) {
                uint4 *dst = ck + ((chain * NC + c + 1) * 64 + slab) * 32 + lane;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    unsigned a[4];
                    as_left(a, s[2 * n], s[2 * n + 1]);
                    dst[n * 256] = make_uint4(a[0], a[1], a[2], a[3]);
                }
            }
        } else if (Rev ? c == edge && c > 0 : c + 1 == edge && c + 1 < NC) {
            // Transpose the two tile axes only on the reverse boundary,
            // so one warp can restore all the values of the same 16 keys.
            float4 *dest = seeds + boundary(chain, nseg, index, slab, lane);
#pragma unroll
            for (int n = 0; n < 16; ++n)
                dest[(Rev ? ((n / 2 - slab) * 16 + slab * 2 + n % 2) : n) * 32] =
                    make_float4(s[n][0], s[n][1], s[n][2], s[n][3]);
            edge += Rev ? -span : span;
            index += Rev ? -1 : 1;
        }
        __syncwarp();
        const int dst = (base + c * C + vr) * W + h * D + 8 * vc;
        uint4 o4 = *reinterpret_cast<uint4 *>(f.v + voff);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane)
            signal(sm(data.empty + pos));
        *reinterpret_cast<uint4 *>(o + dst) = o4;
        if (++pos == P) {
            pos = 0;
            ++phase;
        }
    }
}

int tensor(CUtensorMap *m, const bf16 *base, int n, int h, int segments = 2) {
    cuuint64_t d[3] = {64, (cuuint64_t)n, (cuuint64_t)h * 2}, s[2] = {(cuuint64_t)h * 256, 128};
    cuuint32_t box[3] = {64, 16, (cuuint32_t)segments}, one[3] = {1, 1, 1};
    return cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void *)base, d, s, box, one,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <Walk R, int P>
int launch_map(const bf16 *q, const bf16 *k, const bf16 *t, const bf16 *v, const float *dec, const bf16 *m, bf16 *o,
               float4 *seeds, int B, int T, int H, int span, int ns, uint4 *ck, cudaStream_t s) {
    CUtensorMap mq{}, mk{}, mt{}, mv{};
    constexpr int boxes = R == Read ? 1 : 2;
    if ((R != Restore && tensor(&mq, q, B * T, H, boxes)) || tensor(&mk, k, B * T, H, boxes) ||
        tensor(&mt, t, B * T, H) || tensor(&mv, v, B * T, H, 1))
        return -2;
    constexpr int bytes = sizeof(Data<R, P>);
    static_assert(R == Read || bytes <= 37888);
    static auto ec = cudaFuncSetAttribute(mapped<R, P>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (ec)
        return ec;
    mapped<R, P><<<dim3(B * H * 2, R == Restore ? ns : 1), 160, bytes, s>>>(dec, m, o, seeds, T, H, span, ns, ck, mq,
                                                                            mk, mt, mv);
    return cudaGetLastError();
}

// Z and U are known before differentiating the three key matrices. Form
// dA and dAq once, shared by all eight key slabs, and extract d(write).
template <int WARP>
__global__ void dr_k(const bf16 *__restrict__ u, const bf16 *__restrict__ dv, const bf16 *__restrict__ dout,
                     const float *__restrict__ beta, float *__restrict__ dbeta, uint4 *__restrict__ da, int H, int NC) {
    int chain = blockIdx.y, h = chain % H;
    int c = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (c >= NC)
        return;
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int W = H * 128;
    int start = (chain / H * NC + c) * 16;

    __shared__ bf16 reg[WARP * 3 * M];
    bf16 *line = reg + 3 * M * (threadIdx.x / 32);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int ro = r * 2 + lane / 16;
        int col = lane % 16;
        int idx = (start + ro) * W + h * 128 + col * 8;
        int dest = kda::seg::offset(ro, col);
        cp16(line + dest, dout + idx);
        cp16(line + dest + M, dv + idx);
        cp16(line + dest + M * 2, u + idx);
    }
    cp_commit();
    cp_wait<0>();
    __syncwarp();
    float dr[2][2][4] = {};
#pragma unroll
    for (int x = 0; x < 8; ++x) {
        unsigned a[4], z[4], b[4];
        tile<false>(a, line, x, lane);
        tile<false>(z, line + M, x, lane);
        tile<false>(b, line + 2 * M, x, lane);
        unsigned temp = a[1];
        a[1] = a[2];
        a[2] = temp;
        temp = z[1];
        z[1] = z[2];
        z[2] = temp;
        temp = b[1];
        b[1] = b[2];
        b[2] = temp;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            z[j] ^= 0x80008000u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mma(dr[0][i], z, b[i], b[i + 2]);
            mma(dr[1][i], a, b[i], b[i + 2]);
        }
    }
    if (t == g / 2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int id = (start + g + 8 * j) * H + h;
            float b = beta[id];
            float r = (g & 1) ? dr[0][j][1 + 2 * j] : dr[0][j][2 * j];
            dbeta[id] = -r / fmaxf(b * b, 1e-30f);
        }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 4; ++i)
                if (8 * j + 2 * t + (i & 1) >= g + 8 * (i / 2) + m)
                    dr[m][j][i] = 0.f;
        unsigned ad[4];
        as_left(ad, dr[m][0], dr[m][1]);
        da[((chain * NC + c) * 2 + m) * 32 + lane] = make_uint4(ad[0], ad[1], ad[2], ad[3]);
    }
}
// After the reverse chain computes Z=dV, the state adjoint becomes
// R[c] = Gam[c] * R[c+1] - kb.T @ Z + qb.T @ dO. No key column depends
// on another now. A warp owns sixteen keys through time, which keeps both
// state gradients and the reduction over all values private to the warp.
template <int Warps> struct alignas(16) ColumnFrame {
    bf16 q[256 * Warps], k[256 * Warps], kt[256 * Warps];
    bf16 z[M], v[M], u[M];
    float decay[16 * Warps];
};
static_assert(2 * sizeof(ColumnFrame<4>) <= 37888);
template <int W> __device__ __forceinline__ int at(int row, int col) {
    return row * 16 * W + 8 * (col ^ (row & (W == 2 ? 3 : 7)));
}
template <int W> __device__ __forceinline__ void coltile(unsigned *a, const bf16 *mat, int col, int lane) {
    int r = lane & 15;
    unsigned p = __cvta_generic_to_shared(mat + at<W>(r, col * 2 + lane / 16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(p)
                 : "memory");
}

template <int NW, int DB>
__global__ void __launch_bounds__(32 * NW)
    columns_k(const bf16 *__restrict__ qb, const bf16 *__restrict__ kb, const bf16 *__restrict__ kt,
              const float *__restrict__ gamc, const bf16 *__restrict__ u, const uint4 *__restrict__ ckpt,
              const bf16 *__restrict__ dout, bf16 *__restrict__ dqb, bf16 *__restrict__ dkb, bf16 *__restrict__ dkt,
              const bf16 *__restrict__ dv, float *__restrict__ hc, const float4 *__restrict__ seeds,
              const uint4 *__restrict__ da, int T, int H, int span) {
    const int chain = blockIdx.x, part = blockIdx.y, h = chain % H, W = H * D, NC = T / C;
    const int tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int w = tid / 32, key = blockIdx.z * NW + w;
    const int row = tid / (2 * NW), col = tid % (2 * NW);
    const int lo = part * span, hi = min(NC, lo + span);
    const int base = (int)(chain / H) * T;
    extern __shared__ __align__(16) unsigned char raw[];
    auto frames = reinterpret_cast<ColumnFrame<NW> *>(raw);
    auto fetch = [&](int c) {
        ColumnFrame<NW> &f = frames[c % DB];
        const int src = (base + c * C) * W + h * D;
        const int off = at<NW>(row, col);
        const int pos = src + row * W + (blockIdx.z * 2 * NW + col) * 8;
        cp16(f.q + off, qb + pos);
        cp16(f.k + off, kb + pos);
        cp16(f.kt + off, kt + pos);
#pragma unroll
        for (int offrow = 0; offrow < 8 / NW; ++offrow) {
            int r = tid / 16 + offrow * NW * 2;
            int i = offset(r, tid % 16);
            int addr = src + r * W + (tid % 16) * 8;
            cp16(f.u + i, u + addr);
            cp16(f.z + i, dv + addr);
            cp16(f.v + i, dout + addr);
        }
        if (tid < 4 * NW)
            cp16(f.decay + tid * 4, gamc + (base / C + c) * W + h * D + blockIdx.z * NW * 16 + tid * 4);
        cp_commit();
    };
    fetch(hi - 1);
    float s[8][2][4] = {};
    uint4 prev[8] = {};
    if (hi < NC) {
        const float4 *in = seeds + boundary(chain, gridDim.y, part, key, lane);
#pragma unroll
        for (int x = 0; x < 8; ++x) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float4 v = in[32 * (2 * x + j)];
                s[x][j][0] = v.x;
                s[x][j][1] = v.y;
                s[x][j][2] = v.z;
                s[x][j][3] = v.w;
            }
            prev[x] = ckpt[(((int)chain * NC + hi) * 64 + key * 8 + x) * 32 + lane];
        }
    }
    for (int c = hi - 1; c >= lo; --c) {
        const int n0 = base + c * C, start = n0 * W + h * D;
        const int item = (int)chain * NC + c;
        const uint4 *ck = ckpt + (item * 64 + key * 8) * 32 + lane;
        // Read the saved bf16 state while reducing the previous tile.
        uint4 next[8] = {};
#pragma unroll
        for (int x = 0; x < 8; x++)
            if (c > 0)
                next[x] = ck[x * 32];
        // The order of the 128-term fp32 sums matches the original bwd4.
        float hcSum = 0;
#pragma unroll
        for (int jx = 0; jx < 4; ++jx) {
            float pair[2][2] = {};
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                int x = jx * 2 + y;
                uint4 f = prev[x];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned a = j ? f.z : f.x, b = j ? f.w : f.y;
                    pair[j][0] += s[x][j][0] * __uint_as_float(a << 16) + s[x][j][2] * __uint_as_float(b << 16);
                    pair[j][1] +=
                        s[x][j][1] * __uint_as_float(a & 0xffff0000u) + s[x][j][3] * __uint_as_float(b & 0xffff0000u);
                }
            }
            float z[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                float a = (g & 1) ? pair[1][k] : pair[0][k];
                float other = (g & 1) ? pair[0][k] : pair[1][k];
                z[k] = a + __shfl_xor_sync(0xffffffffu, other, 4);
            }
            float a = (g & 2) ? z[1] : z[0];
            a += __shfl_xor_sync(0xffffffffu, (g & 2) ? z[0] : z[1], 8);
            a += __shfl_xor_sync(0xffffffffu, a, 16);
            hcSum += a;
        }
        if (g < 4)
            hc[(n0 / C) * W + h * D + key * 16 + 8 * (g & 1) + t * 2 + (g >> 1)] = hcSum;
        cp_wait<0>();
        __syncthreads();
        if (c > lo)
            fetch(c - 1);
        ColumnFrame<NW> &f = frames[c % DB];
        unsigned tk[4], tq[4], tt[4];
        coltile<NW>(tk, f.k, w, lane);
        coltile<NW>(tq, f.q, w, lane);
        coltile<NW>(tt, f.kt, w, lane);
        // Reuse this warp's 16-column input tile. Its q, k and kt operands
        // are now in registers. Drain with contiguous 128-bit stores.
        auto stage = [&](bf16 *to, const float v[2][4]) {
            unsigned a[4];
            as_left(a, v[0], v[1]);
            unsigned ad = __cvta_generic_to_shared(to + at<NW>(lane % 16, w * 2 + lane / 16));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(ad), "r"(a[0]),
                         "r"(a[1]), "r"(a[2]), "r"(a[3])
                         : "memory");
        };
        float dw[2][2][4] = {}, dx[2][4] = {};
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            uint4 sv = next[x];
            prev[x] = sv;
            unsigned n[4], d[4], ub[4], nt[4], ot[4];
            tile<false>(n, f.z, x, lane);
            tile<false>(d, f.v, x, lane);
            tile<false>(ub, f.u, x, lane);
            tile<true, true>(nt, f.z, x, lane);
            tile<true, true>(ot, f.v, x, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                n[i] ^= 0x80008000u;
                nt[i] ^= 0x80008000u;
            }
            unsigned nz[4] = {n[0], n[2], n[1], n[3]}, doa[4] = {d[0], d[2], d[1], d[3]};
            unsigned ua[4] = {ub[0], ub[2], ub[1], ub[3]};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned v0 = tr8(j ? sv.z : sv.x), v1 = tr8(j ? sv.w : sv.y);
                mma(dw[0][j], nz, v0, v1);
                mma(dw[1][j], doa, v0, v1);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s[x][j][i] *= f.decay[w * 16 + j * 8 + t * 2 + (i & 1)];
                v0 = tr8(pack(s[x][j][0], s[x][j][1]));
                v1 = tr8(pack(s[x][j][2], s[x][j][3]));
                mma(dx[j], ua, v0, v1);
                mma(s[x][j], nt, tk[2 * j], tk[2 * j + 1]);
                mma(s[x][j], ot, tq[2 * j], tq[2 * j + 1]);
            }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            uint4 a = da[(item * 2 + m) * 32 + lane];
            unsigned ad[4] = {a.x, a.y, a.z, a.w}, dat[4];
            dat[0] = tr8(ad[0]);
            dat[1] = tr8(ad[2]);
            dat[2] = tr8(ad[1]);
            dat[3] = tr8(ad[3]);
            mma(dw[m][0], ad, tt[0], tt[1]);
            mma(dw[m][1], ad, tt[2], tt[3]);
            stage(m ? f.q : f.k, dw[m]);
            unsigned *b = m ? tq : tk;
            mma(dx[0], dat, b[0], b[1]);
            mma(dx[1], dat, b[2], b[3]);
        }
        stage(f.kt, dx);
        __syncwarp();
        int r = lane / 2, z = w * 2 + lane % 2;
        const int idx = at<NW>(r, z);
        const int addr = start + r * W + blockIdx.z * 16 * NW + z * 8;
        *reinterpret_cast<uint4 *>(dqb + addr) = *reinterpret_cast<uint4 *>(f.q + idx);
        *reinterpret_cast<uint4 *>(dkb + addr) = *reinterpret_cast<uint4 *>(f.k + idx);
        *reinterpret_cast<uint4 *>(dkt + addr) = *reinterpret_cast<uint4 *>(f.kt + idx);
    }
}

} // namespace seg
} // namespace kda

extern "C" int chain(const bf16 *q, const bf16 *k, const bf16 *t, const bf16 *v, const float *dec, const bf16 *m,
                     bf16 *o, float4 *seeds, int B, int T, int H, int span, int reverse, cudaStream_t s) {
    int ns = (T / 16 + span - 1) / span;
    using namespace kda::seg;
    if (reverse)
        return launch_map<Adjoint, 2>(q, k, t, v, dec, m, o, seeds, B, T, H, span, ns, nullptr, s);
    return launch_map<Read, 4>(q, k, t, v, dec, m, o, seeds, B, T, H, span, ns, nullptr, s);
}
extern "C" int restore(const bf16 *k, const bf16 *t, const bf16 *v, const float *dec, const bf16 *m, bf16 *u, uint4 *ck,
                       float4 *seeds, int B, int T, int H, int span, cudaStream_t s) {
    int ns = (T / 16 + span - 1) / span;
    using namespace kda::seg;
    return launch_map<Restore, 3>(nullptr, k, t, v, dec, m, u, seeds, B, T, H, span, ns, ck, s);
}
extern "C" int grads(const bf16 *q, const bf16 *k, const bf16 *t, const float *gamc, const float *beta, const bf16 *u,
                     const uint4 *ckpt, const bf16 *dout, bf16 *dqb, bf16 *dkb, bf16 *dkt, const bf16 *dv, float *dbeta,
                     float *hc, const float4 *seeds, uint4 *da, int B, int T, int H, int span, cudaStream_t s) {

    int ns = (T / 16 + span - 1) / span;
    kda::seg::dr_k<2><<<dim3((T / 16 + 1) / 2, B * H), 64, 0, s>>>(u, dv, dout, beta, dbeta, da, H, T / 16);
    constexpr int mem = 2 * sizeof(kda::seg::ColumnFrame<4>);
    kda::seg::columns_k<4, 2><<<dim3(B * H, ns, 2), 128, mem, s>>>(q, k, t, gamc, u, ckpt, dout, dqb, dkb, dkt, dv, hc,
                                                                   seeds, da, T, H, span);
    return cudaGetLastError();
}
