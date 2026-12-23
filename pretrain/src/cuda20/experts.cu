// Training kernels for SM90a, 256 experts, 1280 channels, width 320.
// See the PTX ISA sections on asynchronous tensor copies, mbarrier, and
// the shared-memory matrix descriptor for wgmma.mma_async. The matrix
// operands are bf16 with fp32 accumulators throughout.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
namespace wg {
using bf = unsigned short;
using u64 = unsigned long long;
using ui = unsigned int;
constexpr int D = 1280, SMs = 132;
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
__device__ __forceinline__ void group_sync(int wg) { asm volatile("bar.sync %0,128;" ::"r"(wg) : "memory"); }
__device__ __forceinline__ void barrier_init_done() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wgfence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgwait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int AT = 1, int BT = 1> __device__ __forceinline__ void wg128(float *x, u64 a, u64 b, int accumulate) {
    asm volatile("{ .reg .pred add; setp.ne.s32 add, %66, 0;"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%"
                 "27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%"
                 "52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, add, 1, 1, %67, %68; }"
                 : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]),
                   "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]),
                   "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]),
                   "+f"(x[23]), "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]),
                   "+f"(x[30]), "+f"(x[31]), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35]), "+f"(x[36]),
                   "+f"(x[37]), "+f"(x[38]), "+f"(x[39]), "+f"(x[40]), "+f"(x[41]), "+f"(x[42]), "+f"(x[43]),
                   "+f"(x[44]), "+f"(x[45]), "+f"(x[46]), "+f"(x[47]), "+f"(x[48]), "+f"(x[49]), "+f"(x[50]),
                   "+f"(x[51]), "+f"(x[52]), "+f"(x[53]), "+f"(x[54]), "+f"(x[55]), "+f"(x[56]), "+f"(x[57]),
                   "+f"(x[58]), "+f"(x[59]), "+f"(x[60]), "+f"(x[61]), "+f"(x[62]), "+f"(x[63])
                 : "l"(a), "l"(b), "r"(accumulate), "n"(AT), "n"(BT));
}

template <int AT = 1, int BT = 1> __device__ __forceinline__ void wg192(float *x, u64 a, u64 b, int accumulate) {
    asm volatile(
        "{ .reg .pred add; setp.ne.s32 add, %98, 0;"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
        "29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%"
        "56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%"
        "83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, add, 1, 1, %99, %100; }"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), "+f"(x[8]),
          "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), "+f"(x[16]),
          "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), "+f"(x[24]),
          "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31]), "+f"(x[32]),
          "+f"(x[33]), "+f"(x[34]), "+f"(x[35]), "+f"(x[36]), "+f"(x[37]), "+f"(x[38]), "+f"(x[39]), "+f"(x[40]),
          "+f"(x[41]), "+f"(x[42]), "+f"(x[43]), "+f"(x[44]), "+f"(x[45]), "+f"(x[46]), "+f"(x[47]), "+f"(x[48]),
          "+f"(x[49]), "+f"(x[50]), "+f"(x[51]), "+f"(x[52]), "+f"(x[53]), "+f"(x[54]), "+f"(x[55]), "+f"(x[56]),
          "+f"(x[57]), "+f"(x[58]), "+f"(x[59]), "+f"(x[60]), "+f"(x[61]), "+f"(x[62]), "+f"(x[63]), "+f"(x[64]),
          "+f"(x[65]), "+f"(x[66]), "+f"(x[67]), "+f"(x[68]), "+f"(x[69]), "+f"(x[70]), "+f"(x[71]), "+f"(x[72]),
          "+f"(x[73]), "+f"(x[74]), "+f"(x[75]), "+f"(x[76]), "+f"(x[77]), "+f"(x[78]), "+f"(x[79]), "+f"(x[80]),
          "+f"(x[81]), "+f"(x[82]), "+f"(x[83]), "+f"(x[84]), "+f"(x[85]), "+f"(x[86]), "+f"(x[87]), "+f"(x[88]),
          "+f"(x[89]), "+f"(x[90]), "+f"(x[91]), "+f"(x[92]), "+f"(x[93]), "+f"(x[94]), "+f"(x[95])
        : "l"(a), "l"(b), "r"(accumulate), "n"(AT), "n"(BT));
}

__device__ __forceinline__ void load_tma(ui dst, u64 desc, ui bar, int k0, int ni, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];" ::"r"(
            dst),
        "l"(desc), "r"(k0), "r"(ni), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void add_tma(u64 desc, ui src, int row, int ni) {
    asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.bulk_group [%0,{0,%1,%2}],[%3];" ::"l"(desc),
                 "r"(row), "r"(ni), "r"(src)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ void store_tma(u64 desc, ui src, int row, int ni) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{0,%1,%2}],[%3];" ::"l"(desc), "r"(row),
                 "r"(ni), "r"(src)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
template <int pending> __device__ __forceinline__ void twait() {
    asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(pending) : "memory");
}
template <int K, int Width> __device__ __forceinline__ u64 desc(ui p) {
    return (u64(Width == 64 ? 1 : 2) << 62) | (u64(8 * Width / 8) << 32) | (u64(K * Width / 8) << 16) |
           ((p >> 4) & 0x3fffu);
}

// Gathered matrix product. Forward computes 320 columns at a time.
// Backward computes the activation gradient in one tile. One warp group gathers 64 tokens and
// issues TMA reads of W_d. One group forms dA. The remaining eight
// warps use the same bf16 dA rounding and 32-lane reduction as the
// original dswiglu_k<10>. The saved pre-activation and dH alias.
template <int M> __global__ void tasks(const int *__restrict__ cu, int *__restrict__ table) {
    // Build a run of 64-token tiles per expert. The token list itself
    // stays in stable order. Row index low 20 bits, e high 8 bits.
    int t = threadIdx.x, lane = t % 32, w = t / 32;
    int start = cu[t], stop = cu[t + 1];
    int len = (stop - start + M - 1) / M, n = len;
    __shared__ int prefix[8];
#pragma unroll
    for (int x = 1; x < 32; x *= 2) {
        int u = __shfl_up_sync(0xffffffffu, n, x);
        if (lane >= x)
            n += u;
    }
    if (lane == 31)
        prefix[w] = n;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 7; ++i)
        if (w > i)
            n += prefix[i];
    if (t == 255)
        table[0] = n;
    for (int i = 0; i < len; ++i)
        table[n - len + 1 + i] = (start + i * M) | (t << 20);
}

__device__ __forceinline__ ui pack(float a, float b) {
    ui x;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(x) : "f"(b), "f"(a));
    return x;
}
__device__ __forceinline__ float value(ui z, int i) { return __uint_as_float(i ? z & 0xffff0000u : z << 16); }
__device__ __forceinline__ int at(int row, int col) { return row * 320 + (col ^ ((row & 7) * 8)); }
__device__ __forceinline__ void stage(bf *scratch, float *sum, int lane, int warp) {
    int row = (lane % 16) + warp * 16, col = (lane / 16) * 8;
#pragma unroll
    for (int i = 0; i < 20; ++i) {
        float *f = sum + 8 * i;
        ui a = pack(f[0], f[1]), b = pack(f[2], f[3]), c = pack(f[4], f[5]), d = pack(f[6], f[7]);
        ui ptr = sm(scratch + at(row, col + i * 16));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" ::"r"(ptr), "r"(a), "r"(b), "r"(c),
                     "r"(d)
                     : "memory");
    }
    __syncwarp();
}
template <int UNR, int NW>
__device__ __forceinline__ void consume(const bf *H, bf *DH, bf *__restrict__ AG, const float *__restrict__ g,
                                        float *__restrict__ dg, const bf *scratch, int lane, int w, int m,
                                        const u64 *full, const u64 *empty, int phase) {
    constexpr int J = 64 / NW;
    struct HRow {
        uint2 raw[5];
        float weight;
    };
    auto load = [&](int r) {
        HRow out;
        int z = r;
        if (r >= m)
            return HRow{};
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            int col = lane * 2 + i * 64;
            out.raw[i] = *reinterpret_cast<const uint2 *>(H + 640 * z + 2 * col);
        }
        out.weight = g[z];
        return out;
    };
    // Fetch the next activation rows while dA is still in flight. Each warp
    // reads and overwrites only its own rows, including the final short tile.
    HRow pending[UNR];
#pragma unroll
    for (int i = 0; i < UNR; ++i)
        pending[i] = load(w + NW * i);
    wait(sm(full), phase);
#pragma unroll 1
    for (int j = 0; j < J; j += UNR) {
        HRow u[UNR];
#pragma unroll
        for (int i = 0; i < UNR; ++i) {
            u[i] = pending[i];
            if (j + UNR < J)
                pending[i] = load(w + (j + UNR + i) * NW);
        }
#pragma unroll
        for (int o = 0; o < UNR; ++o) {
            int r = w + (j + o) * NW;
            ui z[5];
#pragma unroll
            for (int i = 0; i < 5; ++i)
                z[i] = *reinterpret_cast<const ui *>(scratch + at(r, lane * 2 + 64 * i));
            float wgt = u[o].weight, dgate = 0;
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                ui a[2];
                float post[2];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    ui v = t ? u[o].raw[i].y : u[o].raw[i].x;
                    float x = value(v, 0), up = value(v, 1);
                    float f = __frcp_rn(1.f + __expf(-x));
                    float act = f * x, y = act * up;
                    float da = value(z[i], t);
                    dgate += da * y;
                    float d = da * wgt;
                    a[t] = pack(d * up * (f + act * (1.f - f)), d * act);
                    post[t] = wgt * y;
                }
                int col = lane * 2 + i * 64;
                if (r < m) {
                    *reinterpret_cast<uint2 *>(DH + 640 * r + col * 2) = make_uint2(a[0], a[1]);
                    *reinterpret_cast<ui *>(AG + 320 * r + col) = pack(post[0], post[1]);
                }
            }
#pragma unroll
            for (int i = 16; i; i /= 2)
                dgate += __shfl_xor_sync(0xffffffffu, dgate, i);
            if (!lane && r < m)
                dg[r] = dgate;
        }
    }
    __syncwarp();
    if (!lane)
        arrive(sm(empty));
}

// Match Quack's bf16 gated GEMM epilogue, including the fp32 tanh instruction.
__device__ __forceinline__ float gate(float x, float u) {
    float t, xh = .5f * x;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(xh));
    return (xh * t + xh) * u;
}

// The same gather streams x (or dy) for both products. Each slot
// needs 128 cp.async completions and one TMA transaction for W.
// Each consumer warp releases it *after* its last WGMMA reader.
template <int KT, int S, int split, class Storage>
__device__ __forceinline__ void gather(const bf *__restrict__ x, const int *__restrict__ tok,
                                       const int *__restrict__ cu, const int *__restrict__ table, u64 bmap,
                                       Storage &buf, int tiles) {
    constexpr int NT = 1280 / KT;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int pos = 0, cycle = 0;
    for (int j = blockIdx.x; j < tiles; j += gridDim.x) {
        int item = table[1 + j / split], e = item >> 20, r = item & 0xfffff;
        int m = cu[e + 1] - r;
        constexpr int COL = KT / 8, R = 128 / COL, L = 64 / R;
        int offsets[L];
#pragma unroll
        for (int i = 0; i < L; ++i) {
            int row = i * R + tid / COL;
            offsets[i] = tok[r + (row < m ? row : 0)] * 1280 + (tid % COL) * 8;
        }
#pragma unroll 2
        for (int k = 0; k < NT; ++k) {
            int base = pos;
            if (cycle)
                wait(sm(buf.empty + base), (cycle - 1) & 1);
            ui f = sm(buf.full + base);
            if (warp == (k & 3) && lane == 0)
                load_tma(sm(buf.B[base]), bmap, f, e * 1280 + k * KT, (j % split) * 5, 2 * KT * 320);
#pragma unroll
            for (int i = 0; i < L; ++i) {
                int row = i * R + tid / COL;
                ui p = sm(buf.A[base] + row * KT + (((tid % COL) ^ (row / (8 / COL) & (COL - 1))) * 8));
                asm volatile("cp.async.cg.shared.global [%0], [%1],16;" ::"r"(p), "l"(x + offsets[i] + k * KT)
                             : "memory");
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(f) : "memory");
            if (++pos == S) {
                pos = 0;
                ++cycle;
            }
        }
    }
}
template <int H> __device__ __forceinline__ int off(int r, int c) {
    if constexpr (H == 64)
        return r * 64 + (c ^ (r % 8 * 8));
    else
        return r * 32 + (c ^ ((r / 2) % 4 * 8));
}
// Two groups alternate: one multiplies while the other writes H
// and the gated values. Each operates on its own 64 x 320 tile.
// Registers per group must fit the effective block allocation
// together: 40 + 232 + 232 = 3 * 168.
template <int KT, int S, int EP> struct alignas(1024) Up {
    bf A[S][64 * KT];
    bf B[S][320 * KT];
    bf H[2][EP][64 * 64];
    bf Y[2][EP][64 * 32];
    u64 full[S], empty[S], turn[2];
};
template <int KT, int S, int EP>
__global__ void __launch_bounds__(384, 1)
    gate_up(const bf *__restrict__ x, const int *__restrict__ tok, const int *__restrict__ cu,
            const int *__restrict__ table, const __grid_constant__ CUtensorMap bmap, bf *H, bf *Y) {
    extern __shared__ __align__(1024) unsigned char data[];
    auto &buf = *reinterpret_cast<Up<KT, S, EP> *>(data);
    constexpr int NT = 1280 / KT;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr int split = 2;
    int tiles = table[0] * split;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            init(sm(buf.full + i), 129);
            init(sm(buf.empty + i), 4);
        }
        init(sm(buf.turn + 0), 1);
        init(sm(buf.turn + 1), 1);
        barrier_init_done();
        asm volatile("prefetch.tensormap [%0];" ::"l"(&bmap));
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        gather<KT, S, split>(x, tok, cu, table, (u64)&bmap, buf, tiles);
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
        int group = tid / 128, w = group - 1, local = tid % 128;
        for (int wave = w; wave * gridDim.x + blockIdx.x < tiles; wave += 2) {
            int j = wave * gridDim.x + blockIdx.x;
            int item = table[1 + j / 2], e = item >> 20, r = item & 0xfffff;
            int m = cu[e + 1] - r;
            int pos = wave * NT % S, cycle = wave * NT / S, prev = pos;
            if (wave)
                wait(sm(buf.turn + w), ((wave - 1) / 2) & 1);
            float acc[160];
#pragma unroll
            for (int i = 0; i < 160; ++i)
                asm volatile("" : "=f"(acc[i])::"memory");
            wgfence();
#pragma unroll 2
            for (int k = 0; k < NT; ++k) {
                u64 a = desc<8, KT>(sm(buf.A[pos]));
                u64 b = desc<KT, 64>(sm(buf.B[pos]));
                wait(sm(buf.full + pos), cycle & 1);
                wgfence();
#pragma unroll
                for (int kk = 0; kk < KT / 16; ++kk) {
                    wg192<0, 1>(acc, a + kk * 2, b + kk * 128, (k | kk) != 0);
                    wg128<0, 1>(acc + 96, a + kk * 2, b + kk * 128 + KT * 8 * 3, (k | kk) != 0);
                }
                commit();
                wgwait<1>();
                if (k > 0 && lane == 0)
                    arrive(sm(buf.empty + prev));
                prev = pos;
                if (++pos == S) {
                    pos = 0;
                    ++cycle;
                }
            }

            if (!local)
                arrive(sm(buf.turn + 1 - w));
            wgwait<0>();
#pragma unroll
            for (int i = 0; i < 160; ++i)
                asm volatile("" : "+f"(acc[i])::"memory");
            if (!lane)
                arrive(sm(buf.empty + prev));
            int gw = warp % 4;
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                int st = i % EP, block = 5 * (j % 2) + i;
                if (i >= EP) {
                    group_sync(group);
                }
                bf *h = buf.H[w][st];
                bf *a = buf.Y[w][st];
                float *v = acc + i * 32;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    int row = gw * 16 + lane % 16, col = (lane / 16 + 2 * l) * 8;
                    ui ptr = sm(h + off<64>(row, col));
                    float *q = v + l * 8;
                    ui t0 = pack(q[0], q[1]), t1 = pack(q[2], q[3]), t2 = pack(q[4], q[5]), t3 = pack(q[6], q[7]);
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" ::"r"(ptr), "r"(t0),
                                 "r"(t1), "r"(t2), "r"(t3)
                                 : "memory");
#pragma unroll
                    for (int yy = 0; yy < 2; ++yy) {
                        int col4 = lane % 4;
                        int rr = gw * 16 + lane / 4 + yy * 8;
                        float u = gate(q[2 * yy], q[2 * yy + 1]);
                        float up = gate(q[4 + 2 * yy], q[5 + 2 * yy]);
                        ui p = pack(u, up);
                        int base = l * 8 + col4;
                        a[off<32>(rr, base)] = p;
                        a[off<32>(rr, base + 4)] = p >> 16;
                    }
                }
                group_sync(group);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int rr = u * 16 + local / 8;
                    int col = (local % 8) * 8;
                    if (rr < m)
                        *reinterpret_cast<uint4 *>(H + (r + rr) * 640 + block * 64 + col) =
                            *reinterpret_cast<uint4 *>(h + off<64>(rr, col));
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int rr = u * 32 + local / 4;
                    int col = (local % 4) * 8;
                    if (rr < m)
                        *reinterpret_cast<uint4 *>(Y + (r + rr) * 320 + block * 32 + col) =
                            *reinterpret_cast<uint4 *>(a + off<32>(rr, col));
                }
            }
            group_sync(group);
        }
    }
}

template <int KT, int S, int EP> struct alignas(1024) Work {
    bf A[S][64 * KT];
    bf B[S][320 * KT];
    bf da[EP][64 * 320];
    u64 full[S], empty[S], done[EP], released[EP];
};
template <int KT, int S, int EP, int NW, int UNR>
__global__ void __launch_bounds__(256 + 32 * NW, 1)
    gate_grad(const bf *__restrict__ x, const int *__restrict__ tok, const int *__restrict__ cu,
              const int *__restrict__ table, const __grid_constant__ CUtensorMap bmap, bf *DH, bf *__restrict__ A,
              const bf *cache, const float *__restrict__ gates, float *__restrict__ dg) {
    extern __shared__ __align__(1024) unsigned char data[];
    auto &buf = *reinterpret_cast<Work<KT, S, EP> *>(data);
    constexpr int NT = 1280 / KT;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr int split = 1;
    int tiles = table[0] * split;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            init(sm(buf.full + i), 129);
            init(sm(buf.empty + i), 4);
        }
#pragma unroll
        for (int i = 0; i < EP; ++i) {
            init(sm(buf.done + i), 4);
            init(sm(buf.released + i), NW);
        }
        barrier_init_done();
        asm volatile("prefetch.tensormap [%0];" ::"l"(&bmap));
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
        gather<KT, S, split>(x, tok, cu, table, (u64)&bmap, buf, tiles);
    } else if (threadIdx.x < 256) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
        int pos = 0, cycle = 0;
        for (int wave = 0; wave * gridDim.x + blockIdx.x < tiles; ++wave) {
            int prev = pos;
            float acc[160];
#pragma unroll
            for (int i = 0; i < 160; ++i)
                asm volatile("" : "=f"(acc[i])::"memory");
            wgfence();
#pragma unroll 2
            for (int k = 0; k < NT; ++k) {
                u64 a = desc<8, KT>(sm(buf.A[pos]));
                u64 b = desc<KT, 64>(sm(buf.B[pos]));
                wait(sm(buf.full + pos), cycle & 1);
#pragma unroll
                for (int kk = 0; kk < KT / 16; ++kk) {
                    wg192<0, 1>(acc, a + kk * 2, b + kk * 128, (k | kk) != 0);
                    wg128<0, 1>(acc + 96, a + kk * 2, b + kk * 128 + KT * 8 * 3, (k | kk) != 0);
                }
                commit();
                wgwait<1>();
                if (k > 0 && lane == 0)
                    arrive(sm(buf.empty + prev));
                prev = pos;
                if (++pos == S) {
                    pos = 0;
                    ++cycle;
                }
            }
            if (wave >= EP)
                wait(sm(buf.released + wave % EP), (wave / EP - 1) & 1);
            wgwait<0>();
#pragma unroll
            for (int i = 0; i < 160; ++i)
                asm volatile("" : "+f"(acc[i])::"memory");
            if (!lane)
                arrive(sm(buf.empty + prev));
            stage(buf.da[wave % EP], acc, lane, warp % 4);
            if (!lane)
                arrive(sm(buf.done + wave % EP));
        }
    } else {
        static_assert(NW == 8);
        asm volatile("setmaxnreg.dec.sync.aligned.u32 120;" ::: "memory");

        for (int wave = 0; wave * gridDim.x + blockIdx.x < tiles; ++wave) {
            int j = wave * gridDim.x + blockIdx.x;
            int item = table[1 + j / split], e = item >> 20, r = item & 0xfffff;
            int m = cu[e + 1] - r;
            consume<UNR, NW>(cache + r * 640, DH + r * 640, A + r * 320, gates + r, dg + r, buf.da[wave % EP], lane,
                             warp - 8, m, buf.done + wave % EP, buf.released + wave % EP, (wave / EP) & 1);
        }
    }
}
template <int KT, int S, int EP, int NW, int UNR, bool Forward>
int run(const bf *x, const bf *wb, const int *tok, const int *cu, int *table, bf *DH, bf *A, const bf *cache,
        const float *gates, float *dg, int blocks, cudaStream_t st) {
    CUtensorMap wm;
    cuuint64_t dim[3] = {64, 256 * 1280, Forward ? 10 : 5}, strides[2] = {Forward ? 1280 : 640, 128};
    cuuint32_t tt[3] = {64, KT, 5}, unity[3] = {1, 1, 1};
    int ec = cuTensorMapEncodeTiled(&wm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void *)wb, dim, strides, tt, unity,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (ec)
        return -ec;
    if constexpr (Forward) {
        tasks<64><<<1, 256, 0, st>>>(cu, table);
        constexpr int bytes = sizeof(Up<KT, S, EP>);
        static_assert(bytes <= 232448);
        static auto code = cudaFuncSetAttribute(gate_up<KT, S, EP>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (code)
            return code;
        gate_up<KT, S, EP><<<blocks, 384, bytes, st>>>(x, tok, cu, table, wm, DH, A);
    } else {
        // Reuse the tile list saved in the matching forward pass.
        constexpr int bytes = sizeof(Work<KT, S, EP>);
        static_assert(bytes <= 232448);
        static auto code =
            cudaFuncSetAttribute(gate_grad<KT, S, EP, NW, UNR>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (code)
            return code;
        gate_grad<KT, S, EP, NW, UNR>
            <<<blocks, 256 + NW * 32, bytes, st>>>(x, tok, cu, table, wm, DH, A, cache, gates, dg);
    }
    return cudaGetLastError();
}
} // namespace wg
extern "C" int activation(const wg::bf *x, const wg::bf *w, const int *tok, const int *cu, int *table, wg::bf *h,
                          wg::bf *a, cudaStream_t st) {
    return wg::run<64, 4, 1, 0, 0, true>(x, w, tok, cu, table, h, a, nullptr, nullptr, nullptr, wg::SMs, st);
}
extern "C" int activation_grad(const wg::bf *x, const wg::bf *wd, const int *tok, const int *cu, int *table, wg::bf *h,
                               wg::bf *ag, const float *gates, float *dg, cudaStream_t st) {
    return wg::run<64, 3, 2, 8, 2, false>(x, wd, tok, cu, table, h, ag, h, gates, dg, wg::SMs, st);
}

// For a looped layer, concatenate three products along the reduction
// dimension. Each CTA accumulates one 128 by 320 tile for one routed
// expert and reduces it into a disjoint part of the fp32 accumulator.
// X is gathered along K. Y is packed already, with an independent
// tensor map for each pass. Zero-pad only the unused rows of X.
// Expert zero uses a separate dense product.
namespace wg {
// One warp ranks each expert by the number of 64-token K blocks in
// all three contributions. Within a tie preserve the expert-number order.
__global__ void schedule(const int *a, const int *b, const int *c, int *out, int per, int blocks) {
    const int tid = threadIdx.x, lane = tid & 31;
    int e = (blockIdx.x * 4) + (tid / 32) + 1;
    if (e == 256)
        return;
    auto len = [](const int *x, int i) { return (x[i + 1] - x[i] + 63) / 64; };
    auto key = [&](int i) {
        if (i == 256)
            return 0;
        return (len(a, i) + len(b, i) + len(c, i)) * 256 + 256 - i;
    };
    int rank = 0, my = key(e);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        rank += __popc(__ballot_sync(0xffffffff, key(j * 32 + lane + 1) > my));
    if (lane < per) {
        int k = rank * per + lane;
        int i = k / blocks, size = min(blocks, per * 255 - i * blocks);
        int off = k % blocks;
        if (i % 2)
            off = size - 1 - off;
        out[i * blocks + off] = (e - 1) * per + lane;
    }
}

struct Input {
    const bf *x;
    const int *tok;
    const int *cu;
};
struct Inputs {
    Input v[3];
};
struct Maps {
    CUtensorMap v[3];
};

template <int M, int K, int STAGES> struct alignas(1024) Buffers {
    static constexpr int NW = 40960 / M;
    bf A[STAGES][K * M];
    bf B[STAGES][K * NW];
    float C[2][2][M / 2 * 32];
    u64 full[STAGES], empty[STAGES];
};

template <int Nd, bool First>
__global__ void __launch_bounds__(384, 1)
    weight_grad(Inputs in, const __grid_constant__ Maps bmaps, const __grid_constant__ CUtensorMap out, float *dst,
                const int *__restrict__ order) {
    constexpr int M = 128, K = 64, S = 3, P = 3;
    constexpr int N = 40960 / M, NT = Nd / N, PER = D / M * NT;
    constexpr int NR = M / 128, ROWS = M / 2;
    constexpr int HP = M / 8, T = 32 / HP, Y = K / (T * 4);
    extern __shared__ __align__(1024) unsigned char memory[];
    auto &buf = *reinterpret_cast<Buffers<M, K, S> *>(memory);
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, group = tid / 128, wg = group - 1;
    if (!tid) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            init(sm(buf.full + i), 129);
            init(sm(buf.empty + i), 8);
        }
        barrier_init_done();
#pragma unroll
        for (int i = 0; i < P; ++i)
            asm volatile("prefetch.tensormap [%0];" ::"l"(&bmaps.v[i]));
        asm volatile("prefetch.tensormap [%0];" ::"l"(&out));
    }
    __syncthreads();
    int phase = 0, pos = 0;
    if (group == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
        for (int j = blockIdx.x; j < PER * 255; j += gridDim.x) {
            int tile = order[j];
            int e = tile / PER + 1, mi = tile % PER / NT, ni = tile % NT;
#pragma unroll 1
            for (int pass = 0; pass < P; ++pass) {
                const auto &job = in.v[pass];
                int k0 = job.cu[e], k1 = job.cu[e + 1], rem = k1 - k0;
                const bf *src = job.x + mi * M + lane % HP * 8;
                const int *id = job.tok + k0;
                int row0 = T * warp + lane / HP;
                int dest = lane % HP / 8 * K * 128 + row0 * 128;
#pragma unroll 1
                for (int k = 0; k < rem; k += K) {
                    int rfirst = 4 * T * (lane % Y) + row0;
                    int idx = id[k + (k + rfirst < rem ? rfirst : 0)];
                    if (phase)
                        wait(sm(buf.empty + pos), (phase - 1) & 1);
                    ui bar = sm(buf.full + pos);
                    int loader = (k / K) % 4;
                    if (warp == loader && lane == 0)
                        load_tma(sm(buf.B[pos]), (u64)&bmaps.v[pass], bar, k0 + k, ni * N / 64, 2 * K * N);
                    ui ptr = sm(buf.A[pos]) + dest;
                    auto copy = [&](int i, int size) {
                        int row = row0 + i * T * 4;
                        int q = __shfl_sync(0xffffffffu, idx, i + lane / HP * HP);
                        ui target = ptr + (i * T * 4 * 128) + ((lane ^ row) & 7) * 16;
                        asm volatile("cp.async.cg.shared.global [%0], [%1],16,%2;" ::"r"(target), "l"(src + q * D),
                                     "r"(size)
                                     : "memory");
                    };
                    if (k + K <= rem) {
#pragma unroll
                        for (int i = 0; i < Y; ++i)
                            copy(i, 16);
                    } else {
#pragma unroll
                        for (int i = 0; i < Y; ++i)
                            copy(i, k + row0 + i * T * 4 < rem ? 16 : 0);
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
                    if (++pos == S) {
                        pos = 0;
                        ++phase;
                    }
                }
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
        for (int j = blockIdx.x; j < PER * 255; j += gridDim.x) {
            int tile = order[j];
            int e = tile / PER + 1, mi = tile % PER / NT, ni = tile % NT;
            int length = 0;
#pragma unroll
            for (int j = 0; j < P; ++j)
                length += (in.v[j].cu[e + 1] - in.v[j].cu[e] + K - 1) / K;
            if (!length) {
                // There may be no rows on any of the three visits.
                // Write zero even then, so the optimizer never sees
                // a previous step's gradient for an idle expert.
                if constexpr (First) {
                    int base = e * D + mi * M + wg * ROWS;
                    for (int j = tid % 128; j < ROWS * N / 4; j += 128)
                        *reinterpret_cast<float4 *>(dst + (base + j / (N / 4)) * Nd + ni * N + 4 * (j % (N / 4))) =
                            make_float4(0, 0, 0, 0);
                }
                continue;
            }
            float sum[160];
#pragma unroll
            for (int i = 0; i < 160; ++i)
                asm volatile("" : "=f"(sum[i])::"memory");
            int prev = pos;
            wgfence();
#pragma unroll 1
            for (int it = 0; it < length; ++it) {
                u64 a = desc<K, 64>(sm(buf.A[pos] + wg * K * ROWS));
                u64 b = desc<K, 64>(sm(buf.B[pos]));
                wait(sm(buf.full + pos), phase & 1);
#pragma unroll
                for (int i = 0; i < K / 16; ++i) {
                    wg192(sum, a + i * 128, b + i * 128, it + i != 0);
                    wg128(sum + 96, a + i * 128, b + i * 128 + K * 8 * 3, it + i != 0);
                }
                commit();
                wgwait<1>();
                if (it > 0 && lane == 0)
                    arrive(sm(buf.empty + prev));
                prev = pos;
                if (++pos == S) {
                    pos = 0;
                    ++phase;
                }
            }
            wgwait<0>();
#pragma unroll
            for (int i = 0; i < 160; ++i)
                asm volatile("" : "+f"(sum[i])::"memory");
            if (!lane)
                arrive(sm(buf.empty + prev));
            int base = e * D + mi * M + wg * ROWS;
            int t = lane % 4, r = warp % 4 * 16 + lane / 4;
#pragma unroll
            for (int i = 0; i < N / 32; ++i) {
                int stage = i % 2;
                if (i >= 2 && tid % 128 == 0)
                    twait<1>();
                if (i >= 2)
                    group_sync(group);
#pragma unroll
                for (int j = 0; j < NR; ++j) {
#pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        int row = r + j * 64 + y * 8;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            int col = 2 * t + 8 * c;
                            int idx = 16 * i + c * 4 + 2 * y;
                            float2 f = make_float2(sum[idx], sum[idx + 1]);
                            *reinterpret_cast<float2 *>(buf.C[wg][stage] + row * 32 + (col ^ ((row & 7) * 4))) = f;
                        }
                    }
                }
                barrier_init_done();
                group_sync(group);
                if (tid % 128 == 0) {
                    if constexpr (First)
                        store_tma((u64)&out, sm(buf.C[wg][stage]), base, ni * (N / 32) + i);
                    else
                        add_tma((u64)&out, sm(buf.C[wg][stage]), base, ni * (N / 32) + i);
                }
            }
            if (tid % 128 == 0)
                twait<0>();
            group_sync(group);
        }
    }
}
} // namespace wg

namespace wg {
template <int N, bool First>
int launch(Inputs in, Maps maps, CUtensorMap out, float *dst, const int *order, cudaStream_t st) {
    constexpr int bytes = sizeof(Buffers<128, 64, 3>);
    static_assert(bytes <= 232448);
    static auto code = cudaFuncSetAttribute(weight_grad<N, First>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (code)
        return code;
    weight_grad<N, First><<<SMs, 384, bytes, st>>>(in, maps, out, dst, order);
    return cudaGetLastError();
}
} // namespace wg

extern "C" int multi(const wg::bf *x0, const wg::bf *x1, const wg::bf *x2, const wg::bf *y0, const wg::bf *y1,
                     const wg::bf *y2, const int *t0, const int *t1, const int *t2, const int *c0, const int *c1,
                     const int *c2, float *out, int *order, int r, int n, int first, cudaStream_t st) {
    using namespace wg;
    Inputs input = {{{x0, t0, c0}, {x1, t1, c1}, {x2, t2, c2}}};
    Maps maps{};
    CUtensorMap cm;
    const bf *y[3] = {y0, y1, y2};
    constexpr int m = 128, passes = 3;
    cuuint64_t by[3] = {64, (cuuint64_t)r, (cuuint64_t)n / 64}, bc[3] = {32, 256 * 1280, (cuuint64_t)n / 32};
    cuuint64_t sy[2] = {(cuuint64_t)n * 2, 128}, sc[2] = {(cuuint64_t)n * 4, 128};
    cuuint32_t tt[3] = {64, 64, 5}, ct[3] = {32, (unsigned)m / 2, 1}, unity[3] = {1, 1, 1};
    for (int p = 0; p < passes; ++p) {
        int ec = cuTensorMapEncodeTiled(&maps.v[p], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void *)y[p], by, sy, tt,
                                        unity, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (ec)
            return -ec;
    }
    int ec = cuTensorMapEncodeTiled(&cm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, out, bc, sc, ct, unity,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (ec)
        return -ec - 100;
    schedule<<<64, 128, 0, st>>>(c0, c1, c2, order, 10 * (n / 320), SMs);
    if (n == 640)
        return first ? wg::launch<640, true>(input, maps, cm, out, order, st)
                     : wg::launch<640, false>(input, maps, cm, out, order, st);
    if (n == 320)
        return first ? wg::launch<320, true>(input, maps, cm, out, order, st)
                     : wg::launch<320, false>(input, maps, cm, out, order, st);
    return -1;
}
