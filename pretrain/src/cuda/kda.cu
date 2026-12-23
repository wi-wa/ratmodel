// Kimi Delta Attention: the kernels of a KDA layer between its projections and W_o (included at the end of moek.cu).
//
// The layer (src/ref_model.py: kda_inputs, kda_scan, kda_output). Every head keeps a state S [D keys][D values]; at
// token t, with q and k of unit length, g the log of the decay per key dimension and beta the write strength:
//     S <- exp(g_t) * S;   S <- S + beta_t k_t (v_t - S^T k_t)^T;   o_t = S^T q_t
// The kernels take 16 tokens (a chunk) at a time. With gam_i = g_0 + .. + g_i inside the chunk:
//     kb_i = k_i exp(gam_i)      qb_i = q_i exp(gam_i)      kt_i = k_i exp(-gam_i)      Gam = exp(gam_15)
//     A  = kb kt^T, below the diagonal        A_ij  = sum_d k_i k_j exp(gam_i - gam_j): key j as key i still sees it
//     Aq = qb kt^T, on and below it
//     u_i = beta_i (v_i - kb_i S - sum_{j<i} A_ij u_j)       what token i writes: u = M (v - kb S), M = (1 + beta A)^-1 beta
//     o_i = qb_i S + sum_{j<=i} Aq_ij u_j
//     S  <- Gam * (S + kt^T u)                               (row d of S times Gam_d)
// exp(-gam) is why the decay is bounded (kda_decay): a chunk decays by at most exp(-80), which fp32 and bf16 hold.
//
// Three kinds of kernel:
//   prep_k / prep_bwd_k, conv_bwd_k, out_fwd_k / out_bwd_k   everything per element (the filters, SiLU, the scalings
//       to unit length and unit rms, the gates, the decays), one warp per chunk of rows, as the kernels of moek.cu
//   fwd_k / bwd_k   the recurrence. One warp runs one chain: one head of one row from its first token to its last
//       (backward: from its last to its first). It does the matrix products on the tensor cores (mma.sync
//       m16n8k16: bf16 operands, fp32 sums) and holds the state in its registers, as the instruction's
//       accumulators. So a GPU core holds as many chains as its registers and shared memory allow, all of a
//       micro-batch's at the main widths, and no warp waits for another: a chain is one long dependency, and what
//       limits it is how long one chunk takes, not how much the GPU can do at once.
//
// Layout of the tensor-core instruction's registers: a lane of the warp (g = lane / 4, t = lane % 4) holds of a 16 x 8
// accumulator tile the elements (row g, col 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1); of a 16 x 16 left
// operand the rows g and g + 8 at the inner indices 2t, 2t + 1, 2t + 8, 2t + 9; of a 16 x 8 right operand the column g
// at those four inner indices. So:
//   - two accumulator tiles side by side are a left operand as they are (rounded to bf16): the product then sums over
//     their columns and keeps their rows;
//   - the same registers are also a right operand, of the transposed matrix: its rows become the result's columns;
//   - an operand read from memory is pairs of bf16 next to each other along the index that is summed over, so every
//     array is laid out for the product that reads it (some exist with rows per token and with rows per key).
// What a product can sum over is therefore the column index of what the warp holds, or the pair index of an array.
#include <cuda_runtime.h>

namespace kda {
constexpr int C = 16;          // tokens per chunk

__device__ __forceinline__ float ld(const bf16* p) { return __uint_as_float((unsigned int)(*p) << 16); }

__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bfr(float x) { return (__float_as_uint(x) + 0x8000u) >> 16; }        // to bf16, nearest
__device__ __forceinline__ unsigned pack(float lo, float hi) { return bfr(lo) | ((__float_as_uint(hi) + 0x8000u) & 0xffff0000u); }
__device__ __forceinline__ unsigned word(const bf16* m, int ld, int row, int col) { return *reinterpret_cast<const unsigned*>(m + row * ld + col); }
// two accumulator tiles side by side (n = 0: inner 0..7, n = 1: inner 8..15) as a left operand
__device__ __forceinline__ void as_left(unsigned* a, const float* c0, const float* c1) {
    a[0] = pack(c0[0], c0[1]); a[1] = pack(c0[2], c0[3]); a[2] = pack(c1[0], c1[1]); a[3] = pack(c1[2], c1[3]);
}

// ---------------------------------------------------------------------------------------------------------------
// Per element: one warp owns a chunk of 16 rows and goes through them once per block of the row's columns that its
// lanes read in one instruction (VEC columns per lane, 32 VEC in all), so that what a lane keeps in registers stays
// small. A head is D / VEC lanes of one block. These kernels are limited by how many instructions a row costs, so:
// the rows of a chunk are written out one after the other (every address is the block's plus a constant), divisions
// are the approximate ones (an exact one is a dozen instructions and a subroutine), and bf16 is rounded by adding half
// (as exact as rounding to even except on ties).
// ---------------------------------------------------------------------------------------------------------------
constexpr int TAPS = 4;        // taps of the filters

template <int G> __device__ __forceinline__ float head_sum(float x) {      // over the G lanes of a head
    #pragma unroll
    for (int o = G >> 1; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
template <int VEC> __device__ __forceinline__ void load_blkf(const bf16* __restrict__ p, float* v) {     // VEC bf16
    unsigned int raw[VEC / 2];
    if (VEC == 8) { const uint4 x = *reinterpret_cast<const uint4*>(p); raw[0] = x.x; raw[1] = x.y; raw[2] = x.z; raw[3] = x.w; }
    else if (VEC == 4) { const uint2 x = *reinterpret_cast<const uint2*>(p); raw[0] = x.x; raw[1] = x.y; }
    else raw[0] = *reinterpret_cast<const unsigned int*>(p);
    #pragma unroll
    for (int j = 0; j < VEC / 2; ++j) { v[2 * j] = __uint_as_float(raw[j] << 16); v[2 * j + 1] = __uint_as_float(raw[j] & 0xffff0000u); }
}
// the same, or zeros (a row before a sequence's first or after its last)
template <int VEC> __device__ __forceinline__ void load_blkz(const bf16* __restrict__ p, bool there, float* v) {
    if (there) load_blkf<VEC>(p, v);
    else {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) v[j] = 0.f;
    }
}
template <int VEC> __device__ __forceinline__ void store_blk(bf16* __restrict__ p, const float* v) {
    unsigned int w[VEC / 2];
    #pragma unroll
    for (int j = 0; j < VEC / 2; ++j) w[j] = pack(v[2 * j], v[2 * j + 1]);
    if (VEC == 8) { uint4 x; x.x = w[0]; x.y = w[1]; x.z = w[2]; x.w = w[3]; *reinterpret_cast<uint4*>(p) = x; }
    else if (VEC == 4) { uint2 x; x.x = w[0]; x.y = w[1]; *reinterpret_cast<uint2*>(p) = x; }
    else *reinterpret_cast<unsigned int*>(p) = w[0];
}
template <int VEC> __device__ __forceinline__ void load_f32(const float* __restrict__ p, float* v) {
    if (VEC == 2) { const float2 x = *reinterpret_cast<const float2*>(p); v[0] = x.x; v[1] = x.y; return; }
    #pragma unroll
    for (int j = 0; j < VEC; j += 4) { const float4 x = *reinterpret_cast<const float4*>(p + j); v[j] = x.x; v[j + 1] = x.y; v[j + 2] = x.z; v[j + 3] = x.w; }
}
template <int VEC> __device__ __forceinline__ void store_f32(float* __restrict__ p, const float* v) {
    if (VEC == 2) { *reinterpret_cast<float2*>(p) = make_float2(v[0], v[1]); return; }
    #pragma unroll
    for (int j = 0; j < VEC; j += 4) *reinterpret_cast<float4*>(p + j) = make_float4(v[j], v[j + 1], v[j + 2], v[j + 3]);
}
// the four taps of VEC filters (taps [columns][4]) as tp[tap][column]
template <int VEC> __device__ __forceinline__ void load_taps(const float* __restrict__ p, float tp[TAPS][VEC]) {
    #pragma unroll
    for (int c = 0; c < VEC; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(p + c * TAPS);
        tp[0][c] = x.x; tp[1][c] = x.y; tp[2][c] = x.z; tp[3][c] = x.w;
    }
}
// 2^x, 1 / x and log2(x) as the GPU's one instruction each (expf() and a division are several around these)
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float sigm(float x) { return rcp(1.f + ex2(-LOG2E * x)); }
__device__ __forceinline__ float ld_round(float x) { return __uint_as_float((__float_as_uint(x) + 0x8000u) & 0xffff0000u); }      // x as bf16 holds it

// What the recurrence reads, from a KDA layer's projections of its input (src/ref_model.py kda_inputs), a chunk of 16
// tokens per warp (in the kernels, gam is in octaves: exp(gam) = 2^gam):
//   P [N, 3d] bf16: the projections for q, k, v. Each goes through a causal filter of 4 taps along the row (taps
//       [3d][4], the last one the token's own; zeros before a row's first token) and SiLU; q and k are then scaled to
//       unit length per head (RQ, RK [N, heads]: the factors).
//   F [N, d] bf16: the decay's logits: g = floor * sigmoid(ealog[head] * (F + dt)), and gam = the sum of g over the
//       chunk's tokens so far. Written are, for the recurrence's kernels (bf16 [N, d]):
//           QB = q exp(gam)     KB = k exp(gam)     KT = k exp(-gam)     V
//       and GAMC [N / 16, d] fp32: exp(gam) at the chunk's last token.
//   BL [N, blw] bf16, columns boff ..: the write strengths' logits: BETA = sigmoid  (fp32, [N, heads])
template <int PER, int D, int VEC>
__global__ void prep_k(const bf16* __restrict__ P, const bf16* __restrict__ F, const bf16* __restrict__ BL,
                       const float* __restrict__ taps, const float* __restrict__ ealog, const float* __restrict__ dt,
                       bf16* __restrict__ QB, bf16* __restrict__ KB, bf16* __restrict__ KT, bf16* __restrict__ V,
                       float* __restrict__ GAMC, float* __restrict__ BETA, float* __restrict__ RQ, float* __restrict__ RK,
                       int N, int T, int blw, int boff, float floor, float eps, const unsigned char* __restrict__ rs) {
    constexpr int NV = PER / VEC, d = PER * 32, GL = D / VEC, Hd = d / D, SP = 3 * d;
    const int lane = threadIdx.x & 31;
    const long long widx = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = widx * C;
    if (row0 >= N) return;
    // the chunk is not its sequence's first: rows lie before it (rs: chunks where a document of a packed row begins)
    const bool before = row0 % T != 0 && !(rs != nullptr && rs[row0 / C]);
    const float fl2 = floor * LOG2E;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < NV; ++b) {
            const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
            float tp[TAPS][VEC], win[TAPS][VEC];           // win: the rows the filter reads, oldest first
            load_taps<VEC>(taps + (a * d + c0) * TAPS, tp);
            const bf16* pP = P + row0 * SP + a * d + c0;
            #pragma unroll
            for (int j = 0; j < TAPS - 1; ++j) load_blkz<VEC>(pP - (TAPS - 1 - j) * SP, before, win[j]);
            if (a == 2) {
                bf16* pV = V + row0 * d + c0;
                #pragma unroll 4
                for (int r = 0; r < C; ++r) {
                    float y[VEC];
                    load_blkf<VEC>(pP + r * SP, win[3]);
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        const float x = tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        y[c] = x * sigm(x);                 // SiLU
                        win[0][c] = win[1][c]; win[1][c] = win[2][c]; win[2][c] = win[3][c];
                    }
                    store_blk<VEC>(pV + r * d, y);
                }
            } else {
                const float ea = ealog[head];
                float dtv[VEC], gam[VEC], e[VEC];
                load_f32<VEC>(dt + c0, dtv);
                #pragma unroll
                for (int c = 0; c < VEC; ++c) gam[c] = 0.f;
                const bf16* pF = F + row0 * d + c0;
                bf16* pB = (a == 0 ? QB : KB) + row0 * d + c0;
                bf16* pT = KT + row0 * d + c0;
                float* pR = (a == 0 ? RQ : RK) + row0 * Hd + head;
                #pragma unroll 4
                for (int r = 0; r < C; ++r) {
                    float y[VEC], f[VEC], z[VEC], ss = 0.f;
                    load_blkf<VEC>(pP + r * SP, win[3]);
                    load_blkf<VEC>(pF + r * d, f);
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        const float x = tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        y[c] = x * sigm(x);
                        ss += y[c] * y[c];
                        win[0][c] = win[1][c]; win[1][c] = win[2][c]; win[2][c] = win[3][c];
                    }
                    const float rr = rsqrtf(head_sum<GL>(ss) + eps);
                    if (lane % GL == 0) pR[r * Hd] = rr;
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        gam[c] += fl2 * sigm(ea * (f[c] + dtv[c]));
                        const float yu = ld_round(y[c] * rr);        // the unit vector as bf16 (as the reference rounds it)
                        e[c] = ex2(gam[c]);
                        y[c] = yu * e[c];
                        if (a == 1) z[c] = yu * rcp(e[c]);
                    }
                    store_blk<VEC>(pB + r * d, y);
                    if (a == 1) store_blk<VEC>(pT + r * d, z);
                }
                if (a == 1) store_f32<VEC>(GAMC + widx * d + c0, e);
            }
        }
    }
    if (lane < Hd) {
        const bf16* pL = BL + row0 * blw + boff + lane;
        float* pO = BETA + row0 * Hd + lane;
        #pragma unroll 4
        for (int r = 0; r < C; ++r) pO[r * Hd] = sigm(ld(pL + r * blw));
    }
}

// The gradient of prep_k up to the filters' outputs, a chunk per warp. dQB, dKB, dKT, dV: the gradients of its
// outputs (bwd_k); HC [N / 16, d]: the gradient of gam at the chunk's last token from the later tokens (bwd_k);
// GAMC: prep_k's.
//   gradient of the unit q: e dQB;  of the unit k: e dKB + dKT / e   (e = exp(gam)); through the scaling and SiLU -> DY
//   gradient of gam at a token: qb dQB + kb dKB - kt dKT; a log decay gets the sum of those from its token to the
//   chunk's end, plus HC. So k's rows are gone through from the chunk's last to its first (gam is taken back from
//   log GAMC); q's part of the gradient of gam goes from q's pass to k's through DGAM (bf16 [N, d], scratch).
//   DY [N, 3d] bf16: the gradient of the three filters' outputs (before SiLU); conv_bwd_k carries it to P
//   DF [N, d] bf16: the gradient of F;  DBL [N, heads] fp32: of the write strengths' logits
//   ptaps [warps][3d][4], pdt [warps][d], palog [warps][heads]: this warp's part of the gradients of the taps, of dt
//   and of the log of ealog (summed over the warps afterwards)
template <int PER, int D, int VEC>
__global__ void prep_bwd_k(const bf16* __restrict__ P, const bf16* __restrict__ F, const float* __restrict__ RQ,
                           const float* __restrict__ RK, const float* __restrict__ BETA, const float* __restrict__ GAMC,
                           const bf16* __restrict__ dQB, const bf16* __restrict__ dKB, const bf16* __restrict__ dKT,
                           const bf16* __restrict__ dV, const float* __restrict__ HC, const float* __restrict__ dBETA,
                           const float* __restrict__ taps, const float* __restrict__ ealog, const float* __restrict__ dt,
                           bf16* __restrict__ DY, bf16* __restrict__ DF, float* __restrict__ DBL, bf16* __restrict__ DGAM,
                           float* __restrict__ ptaps, float* __restrict__ pdt, float* __restrict__ palog,
                           int N, int T, float floor, const unsigned char* __restrict__ rs) {
    constexpr int NV = PER / VEC, d = PER * 32, GL = D / VEC, Hd = d / D, SP = 3 * d;
    const int lane = threadIdx.x & 31;
    const long long widx = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = widx * C;
    if (row0 >= N) return;
    const bool before = row0 % T != 0 && !(rs != nullptr && rs[row0 / C]);
    const float fl2 = floor * LOG2E;
    for (int b = 0; b < NV; ++b) {
        const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
        const float ea = ealog[head];
        float dtv[VEC];
        load_f32<VEC>(dt + c0, dtv);
        #pragma unroll
        for (int ai = 0; ai < 3; ++ai) {
            const int a = ai == 0 ? 2 : ai - 1;             // v, q, then k (k from the chunk's last row to its first)
            float tp[TAPS][VEC], acc[TAPS][VEC], win[TAPS][VEC];        // win[j]: row r - 3 + j
            load_taps<VEC>(taps + (a * d + c0) * TAPS, tp);
            #pragma unroll
            for (int j = 0; j < TAPS; ++j) for (int c = 0; c < VEC; ++c) acc[j][c] = 0.f;
            const bf16* pP = P + row0 * SP + a * d + c0;
            bf16* pY = DY + row0 * SP + a * d + c0;
            if (a == 2) {
                const bf16* pG = dV + row0 * d + c0;
                #pragma unroll
                for (int j = 0; j < TAPS - 1; ++j) load_blkz<VEC>(pP - (TAPS - 1 - j) * SP, before, win[j]);
                #pragma unroll 4
                for (int r = 0; r < C; ++r) {
                    float dy[VEC];
                    load_blkf<VEC>(pP + r * SP, win[3]);
                    load_blkf<VEC>(pG + r * d, dy);
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        const float x = tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        const float sg = sigm(x);
                        dy[c] *= sg * (1.f + x * (1.f - sg));                          // SiLU'
                        #pragma unroll
                        for (int j = 0; j < TAPS; ++j) acc[j][c] += dy[c] * win[j][c];
                        win[0][c] = win[1][c]; win[1][c] = win[2][c]; win[2][c] = win[3][c];
                    }
                    store_blk<VEC>(pY + r * SP, dy);
                }
            } else if (a == 0) {
                const bf16* pF = F + row0 * d + c0;
                const bf16* pG = dQB + row0 * d + c0;
                const float* pR = RQ + row0 * Hd + head;
                bf16* pM = DGAM + row0 * d + c0;
                float gam[VEC];
                #pragma unroll
                for (int c = 0; c < VEC; ++c) gam[c] = 0.f;
                #pragma unroll
                for (int j = 0; j < TAPS - 1; ++j) load_blkz<VEC>(pP - (TAPS - 1 - j) * SP, before, win[j]);
                #pragma unroll 4
                for (int r = 0; r < C; ++r) {
                    float f[VEC], dy[VEC], yu[VEC], sl[VEC], dgm[VEC], dot = 0.f;
                    load_blkf<VEC>(pP + r * SP, win[3]);
                    load_blkf<VEC>(pF + r * d, f);
                    load_blkf<VEC>(pG + r * d, dy);
                    const float rr = pR[r * Hd];
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        const float x = tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        const float sg = sigm(x);
                        sl[c] = sg * (1.f + x * (1.f - sg));
                        gam[c] += fl2 * sigm(ea * (f[c] + dtv[c]));
                        yu[c] = ld_round(x * sg * rr);                                 // the unit vector as prep_k rounded it
                        dy[c] *= ex2(gam[c]);
                        dgm[c] = yu[c] * dy[c];
                        dot += dgm[c];
                    }
                    store_blk<VEC>(pM + r * d, dgm);
                    dot = head_sum<GL>(dot);
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        dy[c] = rr * (dy[c] - yu[c] * dot) * sl[c];                    // through the scaling to unit length, and SiLU'
                        #pragma unroll
                        for (int j = 0; j < TAPS; ++j) acc[j][c] += dy[c] * win[j][c];
                        win[0][c] = win[1][c]; win[1][c] = win[2][c]; win[2][c] = win[3][c];
                    }
                    store_blk<VEC>(pY + r * SP, dy);
                }
            } else {
                const bf16* pF = F + row0 * d + c0;
                const bf16* pG = dKB + row0 * d + c0;
                const bf16* pH = dKT + row0 * d + c0;
                const bf16* pM = DGAM + row0 * d + c0;
                const float* pR = RK + row0 * Hd + head;
                bf16* pE = DF + row0 * d + c0;
                float gam[VEC], run[VEC], pd[VEC], pal = 0.f;
                load_f32<VEC>(GAMC + widx * d + c0, gam);
                load_f32<VEC>(HC + widx * d + c0, run);
                #pragma unroll
                for (int c = 0; c < VEC; ++c) { gam[c] = lg2(gam[c]); pd[c] = 0.f; }
                #pragma unroll
                for (int j = 0; j < TAPS; ++j) load_blkf<VEC>(pP + (C - TAPS + j) * SP, win[j]);
                #pragma unroll 4
                for (int q = 0; q < C; ++q) {
                    const int r = C - 1 - q;
                    float f[VEC], d1[VEC], d2[VEC], dgm[VEC], dy[VEC], yu[VEC], sl[VEC], dot = 0.f;
                    load_blkf<VEC>(pF + r * d, f);
                    load_blkf<VEC>(pG + r * d, d1);
                    load_blkf<VEC>(pH + r * d, d2);
                    load_blkf<VEC>(pM + r * d, dgm);
                    const float rr = pR[r * Hd];
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {             // g = floor s, s = sigmoid(z), z = ea (f + dt)
                        const float x = tp[0][c] * win[0][c] + tp[1][c] * win[1][c] + tp[2][c] * win[2][c] + tp[3][c] * win[3][c];
                        const float sg = sigm(x);
                        sl[c] = sg * (1.f + x * (1.f - sg));
                        const float z = ea * (f[c] + dtv[c]), sv = sigm(z);
                        const float e = ex2(gam[c]);
                        yu[c] = ld_round(x * sg * rr);
                        d1[c] *= e;
                        d2[c] *= rcp(e);
                        dy[c] = d1[c] + d2[c];
                        run[c] += dgm[c] + yu[c] * (d1[c] - d2[c]);                    // the gradient of this token's log decay
                        const float dz = run[c] * floor * sv * (1.f - sv);
                        pal += dz * z;
                        f[c] = dz * ea;
                        pd[c] += f[c];
                        gam[c] -= fl2 * sv;                                            // gam of the token before
                        dot += dy[c] * yu[c];
                    }
                    store_blk<VEC>(pE + r * d, f);
                    dot = head_sum<GL>(dot);
                    #pragma unroll
                    for (int c = 0; c < VEC; ++c) {
                        dy[c] = rr * (dy[c] - yu[c] * dot) * sl[c];
                        #pragma unroll
                        for (int j = 0; j < TAPS; ++j) acc[j][c] += dy[c] * win[j][c];
                        win[3][c] = win[2][c]; win[2][c] = win[1][c]; win[1][c] = win[0][c];
                    }
                    store_blk<VEC>(pY + r * SP, dy);
                    if (r > 0) load_blkz<VEC>(pP + (r - TAPS) * SP, r >= TAPS || before, win[0]);
                }
                store_f32<VEC>(pdt + widx * d + c0, pd);
                pal = head_sum<GL>(pal);
                if (lane % GL == 0) palog[widx * Hd + head] = pal;
            }
            #pragma unroll
            for (int c = 0; c < VEC; ++c)
                *reinterpret_cast<float4*>(ptaps + ((widx * 3 + a) * d + c0 + c) * TAPS) = make_float4(acc[0][c], acc[1][c], acc[2][c], acc[3][c]);
        }
    }
    if (lane < Hd) {
        const float* pB = BETA + row0 * Hd + lane;
        const float* pG = dBETA + row0 * Hd + lane;
        float* pO = DBL + row0 * Hd + lane;
        #pragma unroll 4
        for (int r = 0; r < C; ++r) { const float be = pB[r * Hd]; pO[r * Hd] = pG[r * Hd] * be * (1.f - be); }
    }
}

// From the filters' outputs to their inputs: dP[t] = sum_m taps[3 - m] DY[t + m], within the row; a chunk per warp.
template <int PER, int D, int VEC>
__global__ void conv_bwd_k(const bf16* __restrict__ DY, const float* __restrict__ taps, bf16* __restrict__ dP, int N, int T,
                           const unsigned char* __restrict__ rs) {
    constexpr int NV = PER / VEC, d = PER * 32, SP = 3 * d;
    const int lane = threadIdx.x & 31;
    const long long row0 = ((long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * C;
    if (row0 >= N) return;
    const bool after = (row0 + C) % T != 0 && !(rs != nullptr && rs[(row0 + C) / C]);     // not its sequence's (document's) last
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < NV; ++b) {
            const int c0 = (b * 32 + lane) * VEC;
            float tp[TAPS][VEC], win[TAPS][VEC];            // win[m]: row r + m
            load_taps<VEC>(taps + (a * d + c0) * TAPS, tp);
            const bf16* pY = DY + row0 * SP + a * d + c0;
            bf16* pO = dP + row0 * SP + a * d + c0;
            #pragma unroll
            for (int m = 0; m < TAPS - 1; ++m) load_blkf<VEC>(pY + m * SP, win[m]);
            #pragma unroll 4
            for (int r = 0; r < C; ++r) {
                float x[VEC];
                load_blkz<VEC>(pY + (r + TAPS - 1) * SP, r + TAPS - 1 < C || after, win[3]);
                #pragma unroll
                for (int c = 0; c < VEC; ++c) {
                    x[c] = tp[3][c] * win[0][c] + tp[2][c] * win[1][c] + tp[1][c] * win[2][c] + tp[0][c] * win[3][c];
                    win[0][c] = win[1][c]; win[1][c] = win[2][c]; win[2][c] = win[3][c];
                }
                store_blk<VEC>(pO + r * SP, x);
            }
        }
    }
}

// A KDA layer's output before W_o (src/ref_model.py kda_output): the read O of every head at unit rms, times the gain
// on [D] (the same for every head), times the gate sigmoid(GLG + gb).  RO [N, heads]: 1 / rms.
template <int PER, int D, int VEC>
__global__ void out_fwd_k(const bf16* __restrict__ O, const bf16* __restrict__ GLG, const float* __restrict__ gb,
                          const float* __restrict__ on, bf16* __restrict__ Y, float* __restrict__ RO, int N, float eps) {
    constexpr int NV = PER / VEC, d = PER * 32, GL = D / VEC, Hd = d / D;
    const int lane = threadIdx.x & 31;
    const long long row0 = ((long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * C;
    if (row0 >= N) return;
    for (int b = 0; b < NV; ++b) {
        const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
        float gbv[VEC], onv[VEC];
        load_f32<VEC>(gb + c0, gbv);
        load_f32<VEC>(on + c0 % D, onv);
        const bf16* pO = O + row0 * d + c0;
        const bf16* pG = GLG + row0 * d + c0;
        bf16* pY = Y + row0 * d + c0;
        float* pR = RO + row0 * Hd + head;
        #pragma unroll 4
        for (int r = 0; r < C; ++r) {
            float o[VEC], gl[VEC], ss = 0.f;
            load_blkf<VEC>(pO + r * d, o);
            load_blkf<VEC>(pG + r * d, gl);
            #pragma unroll
            for (int c = 0; c < VEC; ++c) ss += o[c] * o[c];
            const float rr = rsqrtf(head_sum<GL>(ss) * (1.f / D) + eps);
            if (lane % GL == 0) pR[r * Hd] = rr;
            #pragma unroll
            for (int c = 0; c < VEC; ++c) o[c] *= rr * onv[c] * sigm(gl[c] + gbv[c]);
            store_blk<VEC>(pY + r * d, o);
        }
    }
}

// The gradient of out_fwd_k: dO and dGL (bf16), and this warp's part of the gradients of gb and of on (pgb, pon
// [warps][d]; on's is summed over the heads afterwards).
template <int PER, int D, int VEC>
__global__ void out_bwd_k(const bf16* __restrict__ dY, const bf16* __restrict__ O, const bf16* __restrict__ GLG,
                          const float* __restrict__ RO, const float* __restrict__ gb, const float* __restrict__ on,
                          bf16* __restrict__ dO, bf16* __restrict__ dGL, float* __restrict__ pgb, float* __restrict__ pon, int N) {
    constexpr int NV = PER / VEC, d = PER * 32, GL = D / VEC, Hd = d / D;
    const int lane = threadIdx.x & 31;
    const long long widx = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = widx * C;
    if (row0 >= N) return;
    for (int b = 0; b < NV; ++b) {
        const int c0 = (b * 32 + lane) * VEC, head = c0 / D;
        float gbv[VEC], onv[VEC], pg[VEC], po[VEC];
        load_f32<VEC>(gb + c0, gbv);
        load_f32<VEC>(on + c0 % D, onv);
        #pragma unroll
        for (int c = 0; c < VEC; ++c) { pg[c] = 0.f; po[c] = 0.f; }
        const bf16* pD = dY + row0 * d + c0;
        const bf16* pO = O + row0 * d + c0;
        const bf16* pG = GLG + row0 * d + c0;
        const float* pR = RO + row0 * Hd + head;
        bf16* pA = dO + row0 * d + c0;
        bf16* pB = dGL + row0 * d + c0;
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
                o[c] *= rr;                                 // the read at unit rms
                const float w = dy[c] * o[c] * sg;
                po[c] += w;
                gl[c] = w * onv[c] * (1.f - sg);
                pg[c] += gl[c];
                dy[c] *= onv[c] * sg;                       // gradient of the read at unit rms
                t += dy[c] * o[c];
            }
            t = head_sum<GL>(t) * (1.f / D);
            #pragma unroll
            for (int c = 0; c < VEC; ++c) dy[c] = rr * (dy[c] - o[c] * t);
            store_blk<VEC>(pA + r * d, dy);
            store_blk<VEC>(pB + r * d, gl);
        }
        store_f32<VEC>(pgb + widx * d + c0, pg);
        store_f32<VEC>(pon + widx * d + c0, po);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The recurrence: fwd_k. Per chunk, first what all value dimensions share (A, Aq, M), then, 16 value dimensions at a
// time and with ^T for "rows are value dimensions":
//     R^T  = S^T [kb; qb]^T        U^T = (V - kb S)^T M^T        O^T = (qb S)^T + U^T Aq^T        S^T <- (S^T + U^T kt) Gam
//   qb, kb, kt, v [N, H * D] bf16, gamc [N / 16, H * D] fp32 (Gam of every chunk), beta [N, H] fp32  (prep_k)
//   o, u [N, H * D] bf16; ckpt [chain, T / 16, D * D] bf16: the state at the start of every chunk, in the order the
//   warp holds it ([16 value dimensions][8 keys][rows 0..7 | 8..15][lane][key 2t, 2t + 1]), so that a write of the
//   warp is one run of memory; the first chunk's is not written (the state starts at zero). u and ckpt are what
//   bwd_k reads.
// A chunk's rows of the head go between global and shared memory 16 bytes per lane at a time, in both directions:
// what a kernel like this one spends most of its time on is its reads and writes of global memory, by the number of
// 128-byte lines an instruction touches (measured: about as much as eight other instructions per line).
// ---------------------------------------------------------------------------------------------------------------
template <int D> struct FwdMem {
    static constexpr int KQ = 0;                    // bf16 [32][D]: rows 0..15 kb, rows 16..31 qb
    static constexpr int KT = KQ + 64 * D;          // bf16 [16][D]: kt, a row per token
    static constexpr int KTT = KT + 32 * D;         // bf16 [D][16]: kt, a row per key dimension
    static constexpr int VS = KTT + 32 * D;         // bf16 [16][D]: v
    static constexpr int AQ = VS + 32 * D;          // bf16 [16][16]: Aq[i][j] (j <= i)
    static constexpr int M = AQ + 512;              // bf16 [16][16]: M[i][j] (j <= i)
    static constexpr int GAM = M + 512;             // fp32 [D]
    static constexpr int US = GAM + 4 * D;          // bf16 [16][D]: u
    static constexpr int OS = US + 32 * D;          // bf16 [16][D]: o
    static constexpr int SIZE = OS + 32 * D;
};

// the chunk's 16 rows of one head, D bf16 each, from src (row n0, column c0 of rows W wide) to shared memory
template <int D> __device__ __forceinline__ void stage(bf16* dst, const bf16* __restrict__ src, long long n0, int W, int c0, int lane) {
    #pragma unroll
    for (int i = 0; i < D / 16; ++i) {
        const int e8 = (i * 32 + lane) * 8;
        *reinterpret_cast<uint4*>(dst + e8) = *reinterpret_cast<const uint4*>(src + (n0 + e8 / D) * W + c0 + e8 % D);
    }
}
// 16 rows of one head from shared memory to dst (row n0, column c0 of rows W wide); flip: the sign bits to change
template <int D> __device__ __forceinline__ void unstage(bf16* __restrict__ dst, const bf16* src, long long n0, int W, int c0, int lane, unsigned flip) {
    #pragma unroll
    for (int i = 0; i < D / 16; ++i) {
        const int e8 = (i * 32 + lane) * 8;
        uint4 x = *reinterpret_cast<const uint4*>(src + e8);
        x.x ^= flip; x.y ^= flip; x.z ^= flip; x.w ^= flip;
        *reinterpret_cast<uint4*>(dst + (n0 + e8 / D) * W + c0 + e8 % D) = x;
    }
}
// kt [16][D] with a row per token -> [D][16] with a row per key dimension (a lane has D / 32 key dimensions)
template <int D> __device__ __forceinline__ void transpose16(bf16* dst, const bf16* src, int lane) {
    #pragma unroll
    for (int hh = 0; hh < D / 32; ++hh) {
        const int kk = lane + 32 * hh;
        unsigned w[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = (unsigned)src[(2 * j) * D + kk] | ((unsigned)src[(2 * j + 1) * D + kk] << 16);
        uint4 x; x.x = w[0]; x.y = w[1]; x.z = w[2]; x.w = w[3];
        uint4 y; y.x = w[4]; y.y = w[5]; y.z = w[6]; y.w = w[7];
        *reinterpret_cast<uint4*>(dst + kk * 16) = x;
        *reinterpret_cast<uint4*>(dst + kk * 16 + 8) = y;
    }
}
// [A; Aq]^T = kt [kb; qb]^T into cc: tile n = rows 8n .. 8n + 7 of [kb; qb]; element (j, r) is the overlap of kt_j and row r
template <int D> __device__ __forceinline__ void gram(float cc[4][4], const bf16* KT, const bf16* KQ, int lg, int lt) {
    #pragma unroll
    for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) cc[n][i] = 0.f;
    #pragma unroll
    for (int x = 0; x < D / 16; ++x) {
        unsigned a[4] = {word(KT, D, lg, 16 * x + 2 * lt), word(KT, D, lg + 8, 16 * x + 2 * lt),
                         word(KT, D, lg, 16 * x + 8 + 2 * lt), word(KT, D, lg + 8, 16 * x + 8 + 2 * lt)};
        #pragma unroll
        for (int n = 0; n < 4; ++n) mma(cc[n], a, word(KQ, D, 8 * n + lg, 16 * x + 2 * lt), word(KQ, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
    }
}
// M = (1 + beta A)^-1 beta, column `lane` in mm (lanes 0..15): M[i][j] = beta_i ((i == j) - sum_{l<i} A[i][l] M[l][j]).
// A[i][l] = (kt_l . kb_i) is cc[i / 8][(i & 1) + 2 (l / 8)] of lane 4 (l % 8) + (i % 8) / 2; rb: lane i holds beta_i.
__device__ __forceinline__ void substitution(float mm[C], const float cc[4][4], float rb, int lane) {
    #pragma unroll
    for (int i = 0; i < C; ++i) {
        float acc = i == lane ? 1.f : 0.f;
        #pragma unroll
        for (int l = 0; l < i; ++l)
            acc -= __shfl_sync(0xffffffffu, cc[i >> 3][(i & 1) + 2 * (l >> 3)], 4 * (l & 7) + ((i & 7) >> 1)) * mm[l];
        const float bi = __shfl_sync(0xffffffffu, rb, i);       // (every lane must take part in a shuffle: not inside the choice below)
        mm[i] = i < lane ? 0.f : bi * acc;
    }
}

template <int D>
__global__ void fwd_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb, const bf16* __restrict__ kt,
                       const bf16* __restrict__ v, const float* __restrict__ gamc, const float* __restrict__ beta,
                       bf16* __restrict__ o, bf16* __restrict__ u, bf16* __restrict__ ckpt, int T, int H) {
    constexpr int NW = D / 16, N8 = D / 8, NX = D / 16;
    typedef FwdMem<D> FM;
    extern __shared__ __align__(16) unsigned char smb[];
    bf16* KQ = reinterpret_cast<bf16*>(smb + FM::KQ); bf16* KT = reinterpret_cast<bf16*>(smb + FM::KT);
    bf16* KTT = reinterpret_cast<bf16*>(smb + FM::KTT); bf16* VS = reinterpret_cast<bf16*>(smb + FM::VS);
    bf16* AQ = reinterpret_cast<bf16*>(smb + FM::AQ); bf16* Mm = reinterpret_cast<bf16*>(smb + FM::M);
    float* GAM = reinterpret_cast<float*>(smb + FM::GAM);
    bf16* US = reinterpret_cast<bf16*>(smb + FM::US); bf16* OS = reinterpret_cast<bf16*>(smb + FM::OS);
    const int lane = threadIdx.x, lg = lane >> 2, lt = lane & 3;
    const int chain = blockIdx.x, h = chain % H, W = H * D, NC = T / C;
    const long long base = (long long)(chain / H) * T;
    float s[NW][N8][4];
    #pragma unroll
    for (int w = 0; w < NW; ++w) for (int n = 0; n < N8; ++n) for (int i = 0; i < 4; ++i) s[w][n][i] = 0.f;
    for (int c = 0; c < NC; ++c) {
        const long long n0 = base + (long long)c * C;
        // ---- the chunk's inputs into shared memory
        stage<D>(KQ, kb, n0, W, h * D, lane);
        stage<D>(KQ + C * D, qb, n0, W, h * D, lane);
        stage<D>(KT, kt, n0, W, h * D, lane);
        stage<D>(VS, v, n0, W, h * D, lane);
        if (lane < D / 4) *reinterpret_cast<float4*>(GAM + 4 * lane) = *reinterpret_cast<const float4*>(gamc + (n0 / C) * W + h * D + 4 * lane);
        float rb = 0.f;                                          // lanes 0..15: the write strength of token `lane`
        if (lane < C) rb = beta[(n0 + lane) * H + h];
        __syncwarp();
        transpose16<D>(KTT, KT, lane);
        // ---- A, Aq and the forward substitution as a matrix
        float cc[4][4], mm[C];
        gram<D>(cc, KT, KQ, lg, lt);
        #pragma unroll
        for (int n = 2; n < 4; ++n) for (int i = 0; i < 4; ++i) {      // Aq[r - 16][j], j <= r - 16
            const int j = lg + 8 * (i >> 1), r = 8 * n + 2 * lt + (i & 1);
            AQ[(r - C) * 16 + j] = (bf16)(j <= r - C ? bfr(cc[n][i]) : 0u);
        }
        substitution(mm, cc, rb, lane);
        if (lane < C) {
            #pragma unroll
            for (int i = 0; i < C; ++i) Mm[i * 16 + lane] = (bf16)bfr(mm[i]);
        }
        __syncwarp();
        // ---- the value dimensions, 16 at a time
        unsigned* ck1 = reinterpret_cast<unsigned*>(ckpt + ((long long)chain * NC + c + 1) * D * D);
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int vrow = 16 * w + lg;                       // this lane's first value dimension of the slab (its second: + 8)
            float r[4][4];                                      // R^T: tiles 0, 1 the kb rows, tiles 2, 3 the qb rows
            #pragma unroll
            for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) r[n][i] = 0.f;
            #pragma unroll
            for (int x = 0; x < NX; ++x) {
                unsigned a[4];
                as_left(a, s[w][2 * x], s[w][2 * x + 1]);       // tiles 2x, 2x + 1 of the state (what the checkpoint holds)
                #pragma unroll
                for (int n = 0; n < 4; ++n) mma(r[n], a, word(KQ, D, 8 * n + lg, 16 * x + 2 * lt), word(KQ, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
            }
            unsigned ra[4], ua[4];
            float uu[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int m = 0; m < 2; ++m) for (int i = 0; i < 4; ++i)                                         // V - kb S
                r[m][i] = ld(VS + (8 * m + 2 * lt + (i & 1)) * D + vrow + 8 * (i >> 1)) - r[m][i];
            as_left(ra, r[0], r[1]);
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(uu[m], ra, word(Mm, 16, 8 * m + lg, 2 * lt), word(Mm, 16, 8 * m + lg, 2 * lt + 8));
            as_left(ua, uu[0], uu[1]);
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(r[2 + m], ua, word(AQ, 16, 8 * m + lg, 2 * lt), word(AQ, 16, 8 * m + lg, 2 * lt + 8));
            #pragma unroll
            for (int m = 0; m < 2; ++m) for (int i = 0; i < 4; ++i) {      // element (value dimension, token) of U^T and O^T
                const int off = (8 * m + 2 * lt + (i & 1)) * D + vrow + 8 * (i >> 1);
                US[off] = (bf16)((ua[2 * m + (i >> 1)] >> (16 * (i & 1))) & 0xffffu);
                OS[off] = (bf16)bfr(r[2 + m][i]);
            }
            #pragma unroll
            for (int n = 0; n < N8; ++n) {                      // S^T <- (S^T + U^T kt) Gam; kept for bwd_k
                mma(s[w][n], ua, word(KTT, 16, 8 * n + lg, 2 * lt), word(KTT, 16, 8 * n + lg, 2 * lt + 8));
                const float g0 = GAM[8 * n + 2 * lt], g1 = GAM[8 * n + 2 * lt + 1];
                s[w][n][0] *= g0; s[w][n][1] *= g1; s[w][n][2] *= g0; s[w][n][3] *= g1;
                if (c + 1 < NC) {
                    ck1[(w * N8 + n) * 64 + lane] = pack(s[w][n][0], s[w][n][1]);
                    ck1[(w * N8 + n) * 64 + 32 + lane] = pack(s[w][n][2], s[w][n][3]);
                }
            }
        }
        __syncwarp();
        unstage<D>(u, US, n0, W, h * D, lane, 0u);
        unstage<D>(o, OS, n0, W, h * D, lane, 0u);
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The gradient of fwd_k, chunks in reverse; the warp holds dS^T (the adjoint of the state) as fwd_k holds S^T.
// With NZO = [-z; dO] (rows as [kb; qb]) and cut() = "below the diagonal for the kb rows, on and below it for the qb
// rows", per chunk:
//     dS <- Gam * dS                                   (now the adjoint of S0 + kt^T u)
//     dU  = dS^T-part kt (rows v) + Aq^T dO            z = M^T dU, the gradient of v
//     dS <- dS + [kb; qb]^T NZO                        the adjoint of the state at the chunk's start, S0
//     DA  = cut(NZO u^T)
//     gradient of [kb; qb] = NZO S0^T + DA kt          gradient of kt = u (Gam * dS)^T + DA^T [kb; qb]
//     gradient of beta_i = <z_i, u_i> / beta_i^2 = -DA_ii / beta_i^2 before the cut
//     hc = rowsum(dS S) at the chunk's end, before the first line: what gam, the log decays summed from the chunk's
//          first token on, gets at the chunk's last token from all later tokens (gam scales the state they read)
// A product sums over the column index of what the warp holds as accumulators (used as left operand it keeps their
// rows; used as right operand their rows become its columns), or over the index along which an array in memory has
// its pairs. So z is computed twice (rows v for dS, rows = tokens for the products that sum over v), and Gam * dS
// and S0 are read from shared memory with two 16-bit reads per operand word.
// The gradients of q, k and of the log decays follow from these in prep_bwd_k, per element. (The decays' gets its
// parts, kb dkb + qb dqb - kt dkt, from gradients already rounded to bf16, and the parts cancel in part: the decays'
// parameters have gradients 1 to 4.5% off, the others 0.5%. Formed here from the fp32 sums it was twice as exact and
// cost 0.5 ms per layer; training did not show it. README, "KDA layers".)
// ---------------------------------------------------------------------------------------------------------------
template <int D> struct BwdMem {
    static constexpr int KQ = 0;                    // bf16 [32][D]: rows 0..15 kb, rows 16..31 qb
    static constexpr int KQT = KQ + 64 * D;         // bf16 [D][32]: the same, a row per key dimension
    static constexpr int KT = KQT + 64 * D;         // bf16 [16][D]
    static constexpr int KTT = KT + 32 * D;         // bf16 [D][16]
    static constexpr int DO = KTT + 32 * D;         // bf16 [16][D]: dO
    static constexpr int US = DO + 32 * D;          // bf16 [16][D]: u
    static constexpr int NZ = US + 32 * D;          // bf16 [16][D]: -z
    static constexpr int WB = NZ + 32 * D;          // bf16 [32][D]: the gradient of [kb; qb]
    static constexpr int XB = WB + 64 * D;          // bf16 [16][D]: the gradient of kt
    static constexpr int SB = XB + 32 * D;          // bf16 [D * D]: Gam * dS, later S0, in the warp's register order
    static constexpr int AQT = SB + 2 * D * D;      // bf16 [16][16]: Aq[j][i] at [i][j] (j >= i)
    static constexpr int MT = AQT + 512;            // bf16 [16][16]: M[i][l] at [l][i] (i >= l)
    static constexpr int GAM = MT + 512;            // fp32 [D]
    static constexpr int BETA = GAM + 4 * D;        // fp32 [16]
    static constexpr int SIZE = BETA + 64;
};      // (SIZE + 1 KB that CUDA keeps per block, times the 6 chains a GPU core must hold, has to stay within its 228 KB)

// [32][D] with a row per token -> [D][32] with a row per key dimension
template <int D> __device__ __forceinline__ void transpose32(bf16* dst, const bf16* src, int lane) {
    #pragma unroll
    for (int hh = 0; hh < D / 32; ++hh) {
        const int kk = lane + 32 * hh;
        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            unsigned w[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = (unsigned)src[(8 * q4 + 2 * j) * D + kk] | ((unsigned)src[(8 * q4 + 2 * j + 1) * D + kk] << 16);
            uint4 x; x.x = w[0]; x.y = w[1]; x.z = w[2]; x.w = w[3];
            *reinterpret_cast<uint4*>(dst + kk * 32 + 8 * q4) = x;
        }
    }
}
// Right operand (inner: value dimensions 16x .. 16x + 15, column: key dimension 8n + lg) of a state kept in the warp's
// register order ([slab][key tile][rows 0..7 | 8..15][lane][key 2t, 2t + 1]): its pairs lie along the keys, so each
// word of the operand, a pair along the values, is two 16-bit reads.
template <int D> __device__ __forceinline__ void state_cols(const bf16* SB, int x, int n, int lg, int lt, unsigned& b0, unsigned& b1) {
    const bf16* blk = SB + (x * (D / 8) + n) * 128;
    const int e = 2 * (8 * lt + (lg >> 1)) + (lg & 1);
    b0 = (unsigned)blk[e] | ((unsigned)blk[e + 8] << 16);
    b1 = (unsigned)blk[64 + e] | ((unsigned)blk[64 + e + 8] << 16);
}
// a 16 x 16 block of an array in shared memory with a row per token, as left operand (rows lg, lg + 8; inner c0 ..)
__device__ __forceinline__ void left_rows(unsigned* a, const bf16* m, int ld_, int c0, int lg, int lt) {
    a[0] = word(m, ld_, lg, c0 + 2 * lt); a[1] = word(m, ld_, lg + 8, c0 + 2 * lt);
    a[2] = word(m, ld_, lg, c0 + 8 + 2 * lt); a[3] = word(m, ld_, lg + 8, c0 + 8 + 2 * lt);
}

template <int D>
__global__ void bwd_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb, const bf16* __restrict__ kt,
                       const float* __restrict__ gamc, const float* __restrict__ beta, const bf16* __restrict__ u,
                       const bf16* __restrict__ ckpt, const bf16* __restrict__ dout, bf16* __restrict__ dqb,
                       bf16* __restrict__ dkb, bf16* __restrict__ dkt, bf16* __restrict__ dv, float* __restrict__ dbeta,
                       float* __restrict__ hc, int T, int H) {
    constexpr int NW = D / 16, N8 = D / 8, NX = D / 16;
    typedef BwdMem<D> BM;
    extern __shared__ __align__(16) unsigned char smb[];
    bf16* KQ = reinterpret_cast<bf16*>(smb + BM::KQ); bf16* KQT = reinterpret_cast<bf16*>(smb + BM::KQT);
    bf16* KT = reinterpret_cast<bf16*>(smb + BM::KT); bf16* KTT = reinterpret_cast<bf16*>(smb + BM::KTT);
    bf16* DO = reinterpret_cast<bf16*>(smb + BM::DO); bf16* US = reinterpret_cast<bf16*>(smb + BM::US);
    bf16* NZ = reinterpret_cast<bf16*>(smb + BM::NZ); bf16* WB = reinterpret_cast<bf16*>(smb + BM::WB);
    bf16* XB = reinterpret_cast<bf16*>(smb + BM::XB); bf16* SB = reinterpret_cast<bf16*>(smb + BM::SB);
    bf16* AQT = reinterpret_cast<bf16*>(smb + BM::AQT); bf16* MT = reinterpret_cast<bf16*>(smb + BM::MT);
    float* GAM = reinterpret_cast<float*>(smb + BM::GAM); float* BE = reinterpret_cast<float*>(smb + BM::BETA);
    unsigned* SBw = reinterpret_cast<unsigned*>(SB);
    const int lane = threadIdx.x, lg = lane >> 2, lt = lane & 3;
    const int chain = blockIdx.x, h = chain % H, W = H * D, NC = T / C;
    const long long base = (long long)(chain / H) * T;
    float ds[NW][N8][4];
    #pragma unroll
    for (int w = 0; w < NW; ++w) for (int n = 0; n < N8; ++n) for (int i = 0; i < 4; ++i) ds[w][n][i] = 0.f;
    for (int c = NC - 1; c >= 0; --c) {
        const long long n0 = base + (long long)c * C;
        // ---- hc: what the log decays of this chunk and of all before it get from the tokens after the chunk, per key
        // dimension: rowsum(dS S) with both at the chunk's end. dS is in the registers; S, the state the next chunk
        // started from, is still in SB from that chunk's pass (the same order: a lane's words are its elements).
        {
            float hk[N8][2];
            #pragma unroll
            for (int n = 0; n < N8; ++n) {
                hk[n][0] = 0.f; hk[n][1] = 0.f;
                if (c + 1 < NC) {
                    #pragma unroll
                    for (int w = 0; w < NW; ++w) {
                        const unsigned s0 = SBw[(w * N8 + n) * 64 + lane], s1 = SBw[(w * N8 + n) * 64 + 32 + lane];
                        hk[n][0] += ds[w][n][0] * __uint_as_float(s0 << 16) + ds[w][n][2] * __uint_as_float(s1 << 16);
                        hk[n][1] += ds[w][n][1] * __uint_as_float(s0 & 0xffff0000u) + ds[w][n][3] * __uint_as_float(s1 & 0xffff0000u);
                    }
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {               // over the lanes that hold the same keys (same lane % 4)
                        hk[n][p] += __shfl_xor_sync(0xffffffffu, hk[n][p], 4);
                        hk[n][p] += __shfl_xor_sync(0xffffffffu, hk[n][p], 8);
                        hk[n][p] += __shfl_xor_sync(0xffffffffu, hk[n][p], 16);
                    }
                }
                if (lg == 0) *reinterpret_cast<float2*>(hc + (n0 / C) * W + h * D + 8 * n + 2 * lt) = make_float2(hk[n][0], hk[n][1]);
            }
        }
        // ---- the chunk's inputs into shared memory; kb, qb, kt also with a row per key dimension
        stage<D>(KQ, kb, n0, W, h * D, lane);
        stage<D>(KQ + C * D, qb, n0, W, h * D, lane);
        stage<D>(KT, kt, n0, W, h * D, lane);
        stage<D>(DO, dout, n0, W, h * D, lane);
        stage<D>(US, u, n0, W, h * D, lane);
        if (lane < D / 4) *reinterpret_cast<float4*>(GAM + 4 * lane) = *reinterpret_cast<const float4*>(gamc + (n0 / C) * W + h * D + 4 * lane);
        float rb = 0.f;
        if (lane < C) { rb = beta[(n0 + lane) * H + h]; BE[lane] = rb; }
        __syncwarp();
        transpose16<D>(KTT, KT, lane);
        transpose32<D>(KQT, KQ, lane);
        // ---- A, Aq and the substitution as a matrix, laid out for this pass: Aq[j][i] at [i][j], M[i][l] at [l][i]
        float cc[4][4], mm[C];
        gram<D>(cc, KT, KQ, lg, lt);
        #pragma unroll
        for (int n = 2; n < 4; ++n) for (int i = 0; i < 4; ++i) {
            const int j = lg + 8 * (i >> 1), r = 8 * n + 2 * lt + (i & 1);
            AQT[j * 16 + (r - C)] = (bf16)(j <= r - C ? bfr(cc[n][i]) : 0u);
        }
        substitution(mm, cc, rb, lane);
        if (lane < C) {
            #pragma unroll
            for (int i = 0; i < C; ++i) MT[lane * 16 + i] = (bf16)bfr(mm[i]);
        }
        __syncwarp();
        unsigned am[4];                                         // M^T as left operand: z (rows = tokens) = M^T dU
        left_rows(am, MT, 16, 0, lg, lt);
        // ---- the value dimensions, 16 at a time
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int vrow = 16 * w + lg;
            unsigned da[NX][4];
            #pragma unroll
            for (int n = 0; n < N8; ++n) {                      // dS <- Gam * dS, kept (bf16) for the gradient of kt
                const float g0 = GAM[8 * n + 2 * lt], g1 = GAM[8 * n + 2 * lt + 1];
                ds[w][n][0] *= g0; ds[w][n][1] *= g1; ds[w][n][2] *= g0; ds[w][n][3] *= g1;
            }
            #pragma unroll
            for (int x = 0; x < NX; ++x) {
                as_left(da[x], ds[w][2 * x], ds[w][2 * x + 1]);
                SBw[(w * N8 + 2 * x) * 64 + lane] = da[x][0]; SBw[(w * N8 + 2 * x) * 64 + 32 + lane] = da[x][1];
                SBw[(w * N8 + 2 * x + 1) * 64 + lane] = da[x][2]; SBw[(w * N8 + 2 * x + 1) * 64 + 32 + lane] = da[x][3];
            }
            float kd[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};      // dU^T, rows v, columns the chunk's tokens
            #pragma unroll
            for (int x = 0; x < NX; ++x)
                #pragma unroll
                for (int m = 0; m < 2; ++m) mma(kd[m], da[x], word(KT, D, 8 * m + lg, 16 * x + 2 * lt), word(KT, D, 8 * m + lg, 16 * x + 8 + 2 * lt));
            unsigned doa[4];                                    // dO^T as left operand: rows v, inner the tokens
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t0 = 8 * (i >> 1) + 2 * lt, vv = vrow + 8 * (i & 1);
                doa[i] = (unsigned)DO[t0 * D + vv] | ((unsigned)DO[(t0 + 1) * D + vv] << 16);
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(kd[m], doa, word(AQT, 16, 8 * m + lg, 2 * lt), word(AQT, 16, 8 * m + lg, 2 * lt + 8));
            unsigned dua[4], nza[4];
            as_left(dua, kd[0], kd[1]);
            float z[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};       // z^T, rows v
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(z[m], dua, word(MT, 16, 8 * m + lg, 2 * lt), word(MT, 16, 8 * m + lg, 2 * lt + 8));
            as_left(nza, z[0], z[1]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) nza[i] ^= 0x80008000u;
            #pragma unroll
            for (int n = 0; n < N8; ++n) {                      // dS <- dS + NZO^T [kb; qb]
                mma(ds[w][n], nza, word(KQT, 32, 8 * n + lg, 2 * lt), word(KQT, 32, 8 * n + lg, 2 * lt + 8));
                mma(ds[w][n], doa, word(KQT, 32, 8 * n + lg, 16 + 2 * lt), word(KQT, 32, 8 * n + lg, 24 + 2 * lt));
            }
            float zz[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};      // z, rows = tokens, columns v
            mma(zz[0], am, dua[0], dua[2]);
            mma(zz[1], am, dua[1], dua[3]);
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                *reinterpret_cast<unsigned*>(NZ + lg * D + 16 * w + 8 * m + 2 * lt) = pack(zz[m][0], zz[m][1]) ^ 0x80008000u;
                *reinterpret_cast<unsigned*>(NZ + (lg + 8) * D + 16 * w + 8 * m + 2 * lt) = pack(zz[m][2], zz[m][3]) ^ 0x80008000u;
            }
        }
        __syncwarp();
        // ---- DA = NZO u^T (rows r, columns the tokens j), and the same with rows j and columns r
        float dra[2][2][4], dat[4][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) for (int n = 0; n < 2; ++n) for (int i = 0; i < 4; ++i) dra[m][n][i] = 0.f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) dat[n][i] = 0.f;
        #pragma unroll
        for (int x = 0; x < NX; ++x) {
            unsigned anz[4], ado[4], aus[4];
            left_rows(anz, NZ, D, 16 * x, lg, lt);
            left_rows(ado, DO, D, 16 * x, lg, lt);
            left_rows(aus, US, D, 16 * x, lg, lt);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const unsigned b0 = word(US, D, 8 * n + lg, 16 * x + 2 * lt), b1 = word(US, D, 8 * n + lg, 16 * x + 8 + 2 * lt);
                mma(dra[0][n], anz, b0, b1);
                mma(dra[1][n], ado, b0, b1);
                mma(dat[n], aus, word(NZ, D, 8 * n + lg, 16 * x + 2 * lt), word(NZ, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
                mma(dat[2 + n], aus, word(DO, D, 8 * n + lg, 16 * x + 2 * lt), word(DO, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
            }
        }
        if (lt == (lg >> 1)) {                                  // the diagonal of the kb rows: -<z_i, u_i>, tokens lg and lg + 8
            // (A write strength can be so small that its square is zero in fp32; z_i and u_i are then zero as well, and
            // 0 / 0 here made the layer's weights NaN for good: the "unstable" runs at higher KDA rates of 27 Nov.)
            dbeta[(n0 + lg) * H + h] = -dra[0][0][lg & 1] / fmaxf(BE[lg] * BE[lg], 1e-30f);
            dbeta[(n0 + lg + 8) * H + h] = -dra[0][1][(lg & 1) + 2] / fmaxf(BE[lg + 8] * BE[lg + 8], 1e-30f);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) for (int i = 0; i < 4; ++i) {       // the causal parts
            const int r = lg + 8 * (i >> 1), j = 8 * n + 2 * lt + (i & 1);
            if (j >= r) dra[0][n][i] = 0.f;
            if (j > r) dra[1][n][i] = 0.f;
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) {
            const int j = lg + 8 * (i >> 1), r = 8 * n + 2 * lt + (i & 1);
            if (r < C ? j >= r : j > r - C) dat[n][i] = 0.f;
        }
        // ---- the gradient of kt: u (Gam * dS)^T + DA^T [kb; qb]
        {
            float x1[N8][4];
            #pragma unroll
            for (int n = 0; n < N8; ++n) for (int i = 0; i < 4; ++i) x1[n][i] = 0.f;
            #pragma unroll
            for (int x = 0; x < NX; ++x) {
                unsigned aus[4];
                left_rows(aus, US, D, 16 * x, lg, lt);
                #pragma unroll
                for (int n = 0; n < N8; ++n) {
                    unsigned b0, b1;
                    state_cols<D>(SB, x, n, lg, lt, b0, b1);
                    mma(x1[n], aus, b0, b1);
                }
            }
            #pragma unroll
            for (int sx = 0; sx < 2; ++sx) {
                unsigned a[4];
                as_left(a, dat[2 * sx], dat[2 * sx + 1]);
                #pragma unroll
                for (int n = 0; n < N8; ++n) mma(x1[n], a, word(KQT, 32, 8 * n + lg, 16 * sx + 2 * lt), word(KQT, 32, 8 * n + lg, 16 * sx + 8 + 2 * lt));
            }
            #pragma unroll
            for (int n = 0; n < N8; ++n) {
                *reinterpret_cast<unsigned*>(XB + lg * D + 8 * n + 2 * lt) = pack(x1[n][0], x1[n][1]);
                *reinterpret_cast<unsigned*>(XB + (lg + 8) * D + 8 * n + 2 * lt) = pack(x1[n][2], x1[n][3]);
            }
        }
        __syncwarp();
        // ---- the gradient of [kb; qb]: NZO S0^T + DA kt, half of the key dimensions at a time
        if (c > 0) {                                            // S0 (zero for the first chunk) in place of Gam * dS
            const bf16* ck = ckpt + ((long long)chain * NC + c) * D * D;
            #pragma unroll
            for (int i = 0; i < D * D / 256; ++i) *reinterpret_cast<uint4*>(SB + (i * 32 + lane) * 8) = *reinterpret_cast<const uint4*>(ck + (i * 32 + lane) * 8);
        }
        __syncwarp();
        unsigned adr[2][4];
        as_left(adr[0], dra[0][0], dra[0][1]);
        as_left(adr[1], dra[1][0], dra[1][1]);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float w1[2][N8 / 2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m) for (int n = 0; n < N8 / 2; ++n) for (int i = 0; i < 4; ++i) w1[m][n][i] = 0.f;
            if (c > 0) {
                #pragma unroll
                for (int x = 0; x < NX; ++x) {
                    unsigned anz[4], ado[4];
                    left_rows(anz, NZ, D, 16 * x, lg, lt);
                    left_rows(ado, DO, D, 16 * x, lg, lt);
                    #pragma unroll
                    for (int n = 0; n < N8 / 2; ++n) {
                        unsigned b0, b1;
                        state_cols<D>(SB, x, hf * (N8 / 2) + n, lg, lt, b0, b1);
                        mma(w1[0][n], anz, b0, b1);
                        mma(w1[1][n], ado, b0, b1);
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < N8 / 2; ++n) {
                const int kk = 8 * (hf * (N8 / 2) + n);
                const unsigned b0 = word(KTT, 16, kk + lg, 2 * lt), b1 = word(KTT, 16, kk + lg, 2 * lt + 8);
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma(w1[m][n], adr[m], b0, b1);
                    *reinterpret_cast<unsigned*>(WB + (16 * m + lg) * D + kk + 2 * lt) = pack(w1[m][n][0], w1[m][n][1]);
                    *reinterpret_cast<unsigned*>(WB + (16 * m + lg + 8) * D + kk + 2 * lt) = pack(w1[m][n][2], w1[m][n][3]);
                }
            }
        }
        __syncwarp();
        unstage<D>(dkb, WB, n0, W, h * D, lane, 0u);
        unstage<D>(dqb, WB + C * D, n0, W, h * D, lane, 0u);
        unstage<D>(dkt, XB, n0, W, h * D, lane, 0u);
        unstage<D>(dv, NZ, n0, W, h * D, lane, 0x80008000u);
        __syncwarp();
    }
}


// ---------------------------------------------------------------------------------------------------------------
// Heads of D = 128 (fwd4_k, bwd4_k). A warp cannot hold such a state (D * D / 32 = 512 fp32 per lane), so a chain is a
// block of QW = 4 warps, and warp q holds the value dimensions 32q .. 32q + 31 of the state: 128 keys x 32 values, 128
// fp32 per lane, as one warp holds a whole head of 64. The value dimensions do not mix in the recurrence. What they all
// share and what does not depend on the state, Aq and M (from kb, qb, kt, beta), chunkmat_k forms beforehand for all
// chunks at once; the chain only reads them. The four warps fetch the next chunk's rows (cp.async) while they work on
// this one, and the backward also the state checkpoint it needs halfway (29 Nov: forward 2.33 -> 1.40 ms, backward
// 6.00 -> 3.50 ms per layer of 16 rows). Value slab x (16 value dimensions) is warp x / 2's, so the state in shared
// memory and the checkpoints are in the same order as fwd_k's for one warp holding all of it, and the arrays with a
// row per token are whole rows. The backward's gradients of kb, qb, kt and beta sum over all value dimensions: the
// warps first put what they have (Gam * dS, -z) into shared memory, then each forms the gradients of 32 of the key
// dimensions from all of it; hc is summed over the warps in a fixed order (deterministic).
// ---------------------------------------------------------------------------------------------------------------
// QW: warps per chain (4; the forward 8 for micro-batches of few chains: moek_kda_set_qw8)

// stage / unstage, the part of warp q (16-byte pieces i = q, q + QW, ..)
template <int D, int QW> __device__ __forceinline__ void stage_q(bf16* dst, const bf16* __restrict__ src, long long n0, int W, int c0, int lane, int q) {
    #pragma unroll
    for (int i = q; i < D / 16; i += QW) {
        const int e8 = (i * 32 + lane) * 8;
        *reinterpret_cast<uint4*>(dst + e8) = *reinterpret_cast<const uint4*>(src + (n0 + e8 / D) * W + c0 + e8 % D);
    }
}
template <int D, int QW> __device__ __forceinline__ void unstage_q(bf16* __restrict__ dst, const bf16* src, long long n0, int W, int c0, int lane, unsigned flip, int q) {
    #pragma unroll
    for (int i = q; i < D / 16; i += QW) {
        const int e8 = (i * 32 + lane) * 8;
        uint4 x = *reinterpret_cast<const uint4*>(src + e8);
        x.x ^= flip; x.y ^= flip; x.z ^= flip; x.w ^= flip;
        *reinterpret_cast<uint4*>(dst + (n0 + e8 / D) * W + c0 + e8 % D) = x;
    }
}
// asynchronous 16-byte copies global -> shared (cp.async): the next chunk's rows are fetched while this one is worked on
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NPEND> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(NPEND) : "memory"); }
template <int D, int QW> __device__ __forceinline__ void stage_async_q(bf16* dst, const bf16* __restrict__ src, long long n0, int W, int c0, int lane, int q) {
    #pragma unroll
    for (int i = q; i < D / 16; i += QW) {
        const int e8 = (i * 32 + lane) * 8;
        cp16(dst + e8, src + (n0 + e8 / D) * W + c0 + e8 % D);
    }
}

// transpose16 / transpose32, key dimensions lane + 32 q of warp q
template <int D> __device__ __forceinline__ void transpose16_q(bf16* dst, const bf16* src, int lane, int q) {
    if (q >= D / 32) return;
    const int kk = lane + 32 * q;
    unsigned w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = (unsigned)src[(2 * j) * D + kk] | ((unsigned)src[(2 * j + 1) * D + kk] << 16);
    uint4 x; x.x = w[0]; x.y = w[1]; x.z = w[2]; x.w = w[3];
    uint4 y; y.x = w[4]; y.y = w[5]; y.z = w[6]; y.w = w[7];
    *reinterpret_cast<uint4*>(dst + kk * 16) = x;
    *reinterpret_cast<uint4*>(dst + kk * 16 + 8) = y;
}
template <int D> __device__ __forceinline__ void transpose32_q(bf16* dst, const bf16* src, int lane, int q) {
    if (q >= D / 32) return;
    const int kk = lane + 32 * q;
    #pragma unroll
    for (int q4 = 0; q4 < 4; ++q4) {
        unsigned w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = (unsigned)src[(8 * q4 + 2 * j) * D + kk] | ((unsigned)src[(8 * q4 + 2 * j + 1) * D + kk] << 16);
        uint4 x; x.x = w[0]; x.y = w[1]; x.z = w[2]; x.w = w[3];
        *reinterpret_cast<uint4*>(dst + kk * 32 + 8 * q4) = x;
    }
}

// What a chunk's recurrence step needs that does not depend on the state: Aq and M (16 x 16 bf16 each), for every
// chunk of every chain at once, one warp per chunk (blocks of CM_W warps). mats [chain][chunk][512]: Aq then M, in the
// layout fwd4_k reads (TRANS 0: Aq[r][j], M[i][j]) or bwd4_k's (TRANS 1: Aq[j][r], M[j][i]).
constexpr int CM_W = 2;
template <int D, int TRANS>
__global__ void __launch_bounds__(32 * CM_W) chunkmat_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb, const bf16* __restrict__ kt,
                                                      const float* __restrict__ beta, bf16* __restrict__ mats, int T, int H, long long items) {
    __shared__ __align__(16) bf16 sm[CM_W][48 * D + 512];
    const int lane = threadIdx.x & 31, wq = threadIdx.x >> 5, lg = lane >> 2, lt = lane & 3;
    const long long item = (long long)blockIdx.x * CM_W + wq;
    if (item >= items) return;
    const int NC = T / C, W = H * D;
    const long long chain = item / NC;
    const int c = (int)(item % NC), h = (int)(chain % H);
    const long long n0 = (chain / H) * T + (long long)c * C;
    bf16* KQ = sm[wq]; bf16* KT = KQ + 32 * D; bf16* OUT = KT + 16 * D;
    stage<D>(KQ, kb, n0, W, h * D, lane);
    stage<D>(KQ + C * D, qb, n0, W, h * D, lane);
    stage<D>(KT, kt, n0, W, h * D, lane);
    const float rb = lane < C ? beta[(n0 + lane) * H + h] : 0.f;
    __syncwarp();
    float cc[4][4], mm[C];
    gram<D>(cc, KT, KQ, lg, lt);
    #pragma unroll
    for (int n = 2; n < 4; ++n) for (int i = 0; i < 4; ++i) {
        const int j = lg + 8 * (i >> 1), r = 8 * n + 2 * lt + (i & 1);
        OUT[TRANS ? j * 16 + (r - C) : (r - C) * 16 + j] = (bf16)(j <= r - C ? bfr(cc[n][i]) : 0u);
    }
    substitution(mm, cc, rb, lane);
    if (lane < C) {
        #pragma unroll
        for (int i = 0; i < C; ++i) OUT[256 + (TRANS ? lane * 16 + i : i * 16 + lane)] = (bf16)bfr(mm[i]);
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        *reinterpret_cast<uint4*>(mats + item * 512 + (i * 32 + lane) * 8) = *reinterpret_cast<const uint4*>(OUT + (i * 32 + lane) * 8);
}

template <int D, int QW> struct Fwd4Mem {
    static constexpr int KQ = 0;                    // bf16 [2][32][D]: rows 0..15 kb, rows 16..31 qb (two chunks: this, the next)
    static constexpr int KT = KQ + 128 * D;         // bf16 [2][16][D]: kt, a row per token
    static constexpr int VS = KT + 64 * D;          // bf16 [2][16][D]: v
    static constexpr int GAM = VS + 64 * D;         // fp32 [2][D]
    static constexpr int KTT = GAM + 8 * D;         // bf16 [D][16]: kt, a row per key dimension
    static constexpr int US = KTT + 32 * D;         // bf16 [16][D]: u
    static constexpr int OS = US + 32 * D;          // bf16 [16][D]: o
    static constexpr int MATS = OS + 32 * D;        // bf16 [2][512]: Aq and M of the chunk (chunkmat_k), two chunks
    static constexpr int SIZE = MATS + 2048;
};

template <int D, int QW>
__global__ void __launch_bounds__(32 * QW) fwd4_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb, const bf16* __restrict__ kt,
                       const bf16* __restrict__ v, const float* __restrict__ gamc, const bf16* __restrict__ mats,
                       bf16* __restrict__ o, bf16* __restrict__ u, bf16* __restrict__ ckpt, int T, int H,
                       const unsigned char* __restrict__ rs) {
    constexpr int NW = D / 16 / QW, N8 = D / 8, NX = D / 16;
    typedef Fwd4Mem<D, QW> FM;
    extern __shared__ __align__(16) unsigned char smb[];
    const int lane = threadIdx.x & 31, q = threadIdx.x >> 5, lg = lane >> 2, lt = lane & 3;
    bf16* KTT = reinterpret_cast<bf16*>(smb + FM::KTT);
    bf16* US = reinterpret_cast<bf16*>(smb + FM::US); bf16* OS = reinterpret_cast<bf16*>(smb + FM::OS);
    const int chain = blockIdx.x, h = chain % H, W = H * D, NC = T / C;
    const long long base = (long long)(chain / H) * T;
    // the inputs of chunk c into buffer c & 1, asynchronously
    auto fetch = [&](int c) {
        const long long n0 = base + (long long)c * C;
        const int p = c & 1;
        bf16* KQ = reinterpret_cast<bf16*>(smb + FM::KQ) + p * 32 * D;
        stage_async_q<D, QW>(KQ, kb, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(KQ + C * D, qb, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(reinterpret_cast<bf16*>(smb + FM::KT) + p * 16 * D, kt, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(reinterpret_cast<bf16*>(smb + FM::VS) + p * 16 * D, v, n0, W, h * D, lane, q);
        if (q == 0 && lane < D / 4) cp16(reinterpret_cast<float*>(smb + FM::GAM) + p * D + 4 * lane, gamc + (n0 / C) * W + h * D + 4 * lane);
        if (q == 1) for (int i = lane; i < 64; i += 32) cp16(reinterpret_cast<bf16*>(smb + FM::MATS) + p * 512 + 8 * i, mats + ((long long)chain * NC + c) * 512 + 8 * i);
        cp_commit();
    };
    float s[NW][N8][4];
    #pragma unroll
    for (int w = 0; w < NW; ++w) for (int n = 0; n < N8; ++n) for (int i = 0; i < 4; ++i) s[w][n][i] = 0.f;
    fetch(0);
    for (int c = 0; c < NC; ++c) {
        const long long n0 = base + (long long)c * C;
        const int p = c & 1;
        if (c + 1 < NC) {
            fetch(c + 1);
            cp_wait<1>();
        } else cp_wait<0>();
        __syncthreads();                                         // chunk c's rows in shared memory
        const bf16* KQ = reinterpret_cast<const bf16*>(smb + FM::KQ) + p * 32 * D;
        const bf16* KT = reinterpret_cast<const bf16*>(smb + FM::KT) + p * 16 * D;
        const bf16* VS = reinterpret_cast<const bf16*>(smb + FM::VS) + p * 16 * D;
        const float* GAM = reinterpret_cast<const float*>(smb + FM::GAM) + p * D;
        const bf16* AQ = reinterpret_cast<const bf16*>(smb + FM::MATS) + p * 512;
        const bf16* Mm = AQ + 256;
        transpose16_q<D>(KTT, KT, lane, q);
        __syncthreads();                                         // KTT whole
        // ---- this warp's value dimensions, 16 at a time
        unsigned* ck1 = reinterpret_cast<unsigned*>(ckpt + ((long long)chain * NC + c + 1) * D * D);
        const bool zr = rs != nullptr && c + 1 < NC && rs[base / C + c + 1];    // a document begins with the next chunk
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int slab = NW * q + w, vrow = 16 * slab + lg;
            float r[4][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) r[n][i] = 0.f;
            #pragma unroll
            for (int x = 0; x < NX; ++x) {
                unsigned a[4];
                as_left(a, s[w][2 * x], s[w][2 * x + 1]);
                #pragma unroll
                for (int n = 0; n < 4; ++n) mma(r[n], a, word(KQ, D, 8 * n + lg, 16 * x + 2 * lt), word(KQ, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
            }
            unsigned ra[4], ua[4];
            float uu[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int m = 0; m < 2; ++m) for (int i = 0; i < 4; ++i)
                r[m][i] = ld(VS + (8 * m + 2 * lt + (i & 1)) * D + vrow + 8 * (i >> 1)) - r[m][i];
            as_left(ra, r[0], r[1]);
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(uu[m], ra, word(Mm, 16, 8 * m + lg, 2 * lt), word(Mm, 16, 8 * m + lg, 2 * lt + 8));
            as_left(ua, uu[0], uu[1]);
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(r[2 + m], ua, word(AQ, 16, 8 * m + lg, 2 * lt), word(AQ, 16, 8 * m + lg, 2 * lt + 8));
            #pragma unroll
            for (int m = 0; m < 2; ++m) for (int i = 0; i < 4; ++i) {
                const int off = (8 * m + 2 * lt + (i & 1)) * D + vrow + 8 * (i >> 1);
                US[off] = (bf16)((ua[2 * m + (i >> 1)] >> (16 * (i & 1))) & 0xffffu);
                OS[off] = (bf16)bfr(r[2 + m][i]);
            }
            #pragma unroll
            for (int n = 0; n < N8; ++n) {
                mma(s[w][n], ua, word(KTT, 16, 8 * n + lg, 2 * lt), word(KTT, 16, 8 * n + lg, 2 * lt + 8));
                const float g0 = GAM[8 * n + 2 * lt], g1 = GAM[8 * n + 2 * lt + 1];
                s[w][n][0] *= g0; s[w][n][1] *= g1; s[w][n][2] *= g0; s[w][n][3] *= g1;
                if (zr) { s[w][n][0] = 0.f; s[w][n][1] = 0.f; s[w][n][2] = 0.f; s[w][n][3] = 0.f; }      // it starts empty
                if (c + 1 < NC) {
                    ck1[(slab * N8 + n) * 64 + lane] = pack(s[w][n][0], s[w][n][1]);
                    ck1[(slab * N8 + n) * 64 + 32 + lane] = pack(s[w][n][2], s[w][n][3]);
                }
            }
        }
        __syncthreads();                                         // US, OS whole; every read of buffer p done
        unstage_q<D, QW>(u, US, n0, W, h * D, lane, 0u, q);
        unstage_q<D, QW>(o, OS, n0, W, h * D, lane, 0u, q);
    }
}

template <int D, int QW> struct Bwd4Mem {
    static constexpr int KQ = 0;                    // bf16 [2][32][D]: rows 0..15 kb, rows 16..31 qb (this chunk, the next)
    static constexpr int KT = KQ + 128 * D;         // bf16 [2][16][D]
    static constexpr int DO = KT + 64 * D;          // bf16 [2][16][D]: dO
    static constexpr int US = DO + 64 * D;          // bf16 [2][16][D]: u
    static constexpr int GAM = US + 64 * D;         // fp32 [2][D]
    static constexpr int KQT = GAM + 8 * D;         // bf16 [D][32]
    static constexpr int KTT = KQT + 64 * D;        // bf16 [D][16]
    static constexpr int NZ = KTT + 32 * D;         // bf16 [16][D]: -z
    static constexpr int WB = NZ + 32 * D;          // bf16 [32][D]: the gradient of [kb; qb]
    static constexpr int XB = WB + 64 * D;          // bf16 [16][D]: the gradient of kt
    static constexpr int SB = XB + 32 * D;          // bf16 [D * D]: Gam * dS, in fwd_k's checkpoint order
    static constexpr int SB2 = SB + 2 * D * D;      // bf16 [D * D]: S0 of this chunk (fetched while the chunk is worked on)
    static constexpr int BETA = SB2 + 2 * D * D;    // fp32 [16]
    static constexpr int HC = BETA + 64;            // fp32 [QW][D]: every warp's part of hc (summed in a fixed order)
    static constexpr int MATS = HC + 4 * D * QW;    // bf16 [2][512]: Aq and M of the chunk, transposed (chunkmat_k), two chunks
    static constexpr int SIZE = MATS + 2048;
};

template <int D, int QW>
__global__ void __launch_bounds__(32 * QW, 1) bwd4_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb, const bf16* __restrict__ kt,
                       const float* __restrict__ gamc, const float* __restrict__ beta, const bf16* __restrict__ u,
                       const bf16* __restrict__ ckpt, const bf16* __restrict__ dout, const bf16* __restrict__ mats, bf16* __restrict__ dqb,
                       bf16* __restrict__ dkb, bf16* __restrict__ dkt, bf16* __restrict__ dv, float* __restrict__ dbeta,
                       float* __restrict__ hc, int T, int H, const unsigned char* __restrict__ rs) {
    constexpr int NW = D / 16 / QW, N8 = D / 8, NX = D / 16, NQ = N8 / QW;     // NQ: key tiles of a warp in the last part
    typedef Bwd4Mem<D, QW> BM;
    extern __shared__ __align__(16) unsigned char smb[];
    const int lane = threadIdx.x & 31, q = threadIdx.x >> 5, lg = lane >> 2, lt = lane & 3;
    bf16* KQT = reinterpret_cast<bf16*>(smb + BM::KQT); bf16* KTT = reinterpret_cast<bf16*>(smb + BM::KTT);
    bf16* NZ = reinterpret_cast<bf16*>(smb + BM::NZ); bf16* WB = reinterpret_cast<bf16*>(smb + BM::WB);
    bf16* XB = reinterpret_cast<bf16*>(smb + BM::XB); bf16* SB = reinterpret_cast<bf16*>(smb + BM::SB);
    bf16* SB2 = reinterpret_cast<bf16*>(smb + BM::SB2);
    float* BE = reinterpret_cast<float*>(smb + BM::BETA);
    float* HCS = reinterpret_cast<float*>(smb + BM::HC);
    const unsigned* SB2w = reinterpret_cast<const unsigned*>(SB2);
    const int chain = blockIdx.x, h = chain % H, W = H * D, NC = T / C;
    const long long base = (long long)(chain / H) * T;
    float ds[NW][N8][4];
    #pragma unroll
    for (int w = 0; w < NW; ++w) for (int n = 0; n < N8; ++n) for (int i = 0; i < 4; ++i) ds[w][n][i] = 0.f;
    unsigned* SBw = reinterpret_cast<unsigned*>(SB);
    for (int k = lane; k < D; k += 32) HCS[q * D + k] = 0.f;
    // the inputs of chunk c into buffer c & 1 (asynchronous; committed with what follows them)
    auto fetch = [&](int c) {
        const long long n0 = base + (long long)c * C;
        const int p = c & 1;
        bf16* KQb = reinterpret_cast<bf16*>(smb + BM::KQ) + p * 32 * D;
        stage_async_q<D, QW>(KQb, kb, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(KQb + C * D, qb, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(reinterpret_cast<bf16*>(smb + BM::KT) + p * 16 * D, kt, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(reinterpret_cast<bf16*>(smb + BM::DO) + p * 16 * D, dout, n0, W, h * D, lane, q);
        stage_async_q<D, QW>(reinterpret_cast<bf16*>(smb + BM::US) + p * 16 * D, u, n0, W, h * D, lane, q);
        if (q == 0 && lane < D / 4) cp16(reinterpret_cast<float*>(smb + BM::GAM) + p * D + 4 * lane, gamc + (n0 / C) * W + h * D + 4 * lane);
        if (q == 1) for (int i = lane; i < 64; i += 32) cp16(reinterpret_cast<bf16*>(smb + BM::MATS) + p * 512 + 8 * i, mats + ((long long)chain * NC + c) * 512 + 8 * i);
    };
    fetch(NC - 1);
    cp_commit();
    float rb_next = lane < C ? beta[(base + (long long)(NC - 1) * C + lane) * H + h] : 0.f;
    for (int c = NC - 1; c >= 0; --c) {
        const long long n0 = base + (long long)c * C;
        const int p = c & 1;
        const float rb = rb_next;
        if (rs != nullptr && c + 1 < NC && rs[base / C + c + 1]) {      // a document begins with the next chunk: the state
            #pragma unroll                                             // after this one is not carried on (no gradient)
            for (int w = 0; w < NW; ++w) for (int n = 0; n < N8; ++n) for (int i = 0; i < 4; ++i) ds[w][n][i] = 0.f;
        }
        // ---- hc (as bwd_k): this warp's part of rowsum(dS S), into HCS
        if (c + 1 < NC) {
            #pragma unroll
            for (int n = 0; n < N8; ++n) {
                float hk0 = 0.f, hk1 = 0.f;
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    const int slab = NW * q + w;
                    const unsigned s0 = SB2w[(slab * N8 + n) * 64 + lane], s1 = SB2w[(slab * N8 + n) * 64 + 32 + lane];
                    hk0 += ds[w][n][0] * __uint_as_float(s0 << 16) + ds[w][n][2] * __uint_as_float(s1 << 16);
                    hk1 += ds[w][n][1] * __uint_as_float(s0 & 0xffff0000u) + ds[w][n][3] * __uint_as_float(s1 & 0xffff0000u);
                }
                hk0 += __shfl_xor_sync(0xffffffffu, hk0, 4); hk0 += __shfl_xor_sync(0xffffffffu, hk0, 8); hk0 += __shfl_xor_sync(0xffffffffu, hk0, 16);
                hk1 += __shfl_xor_sync(0xffffffffu, hk1, 4); hk1 += __shfl_xor_sync(0xffffffffu, hk1, 8); hk1 += __shfl_xor_sync(0xffffffffu, hk1, 16);
                if (lg == 0) { HCS[q * D + 8 * n + 2 * lt] = hk0; HCS[q * D + 8 * n + 2 * lt + 1] = hk1; }
            }
        }
        // ---- fetch S0 of this chunk (this warp's slabs, after its reads of SB2 above) and the next chunk's inputs
        // (two groups: S0, needed in the middle of this chunk, and the next chunk's inputs, needed at its start)
        if (c > 0) {
            const bf16* ck = ckpt + ((long long)chain * NC + c) * D * D;
            #pragma unroll
            for (int i = NW * q * (N8 / 2); i < NW * (q + 1) * (N8 / 2); ++i)     // a slab is N8 / 2 pieces of 256
                cp16(SB2 + (i * 32 + lane) * 8, ck + (i * 32 + lane) * 8);
        }
        cp_commit();
        if (c > 0) {
            fetch(c - 1);
            rb_next = lane < C ? beta[(n0 - C + lane) * H + h] : 0.f;
        }
        cp_commit();
        if (q == 0 && lane < C) BE[lane] = rb;
        cp_wait<2>();                                           // this chunk's inputs (fetched during the chunk before)
        __syncthreads();
        const bf16* KQ = reinterpret_cast<const bf16*>(smb + BM::KQ) + p * 32 * D;
        const bf16* KT = reinterpret_cast<const bf16*>(smb + BM::KT) + p * 16 * D;
        const bf16* DO = reinterpret_cast<const bf16*>(smb + BM::DO) + p * 16 * D;
        const bf16* US = reinterpret_cast<const bf16*>(smb + BM::US) + p * 16 * D;
        const float* GAM = reinterpret_cast<const float*>(smb + BM::GAM) + p * D;
        const bf16* AQT = reinterpret_cast<const bf16*>(smb + BM::MATS) + p * 512;
        const bf16* MT = AQT + 256;
        if (q == 0) {                                           // hc of this chunk: zero for the last one
            for (int k = lane; k < D; k += 32) {
                float t = 0.f;
                #pragma unroll
                for (int w = 0; w < QW; ++w) t += HCS[w * D + k];
                hc[(n0 / C) * W + h * D + k] = t;
            }
        }
        transpose16_q<D>(KTT, KT, lane, q);
        transpose32_q<D>(KQT, KQ, lane, q);
        __syncthreads();                                        // KTT, KQT whole
        unsigned am[4];
        left_rows(am, MT, 16, 0, lg, lt);
        // ---- this warp's value dimensions, 16 at a time (as bwd_k)
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int slab = NW * q + w, vrow = 16 * slab + lg;
            unsigned da[NX][4];
            #pragma unroll
            for (int n = 0; n < N8; ++n) {
                const float g0 = GAM[8 * n + 2 * lt], g1 = GAM[8 * n + 2 * lt + 1];
                ds[w][n][0] *= g0; ds[w][n][1] *= g1; ds[w][n][2] *= g0; ds[w][n][3] *= g1;
            }
            #pragma unroll
            for (int x = 0; x < NX; ++x) {
                as_left(da[x], ds[w][2 * x], ds[w][2 * x + 1]);
                SBw[(slab * N8 + 2 * x) * 64 + lane] = da[x][0]; SBw[(slab * N8 + 2 * x) * 64 + 32 + lane] = da[x][1];
                SBw[(slab * N8 + 2 * x + 1) * 64 + lane] = da[x][2]; SBw[(slab * N8 + 2 * x + 1) * 64 + 32 + lane] = da[x][3];
            }
            float kd[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int x = 0; x < NX; ++x)
                #pragma unroll
                for (int m = 0; m < 2; ++m) mma(kd[m], da[x], word(KT, D, 8 * m + lg, 16 * x + 2 * lt), word(KT, D, 8 * m + lg, 16 * x + 8 + 2 * lt));
            unsigned doa[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t0 = 8 * (i >> 1) + 2 * lt, vv = vrow + 8 * (i & 1);
                doa[i] = (unsigned)DO[t0 * D + vv] | ((unsigned)DO[(t0 + 1) * D + vv] << 16);
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(kd[m], doa, word(AQT, 16, 8 * m + lg, 2 * lt), word(AQT, 16, 8 * m + lg, 2 * lt + 8));
            unsigned dua[4], nza[4];
            as_left(dua, kd[0], kd[1]);
            float z[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int m = 0; m < 2; ++m) mma(z[m], dua, word(MT, 16, 8 * m + lg, 2 * lt), word(MT, 16, 8 * m + lg, 2 * lt + 8));
            as_left(nza, z[0], z[1]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) nza[i] ^= 0x80008000u;
            #pragma unroll
            for (int n = 0; n < N8; ++n) {
                mma(ds[w][n], nza, word(KQT, 32, 8 * n + lg, 2 * lt), word(KQT, 32, 8 * n + lg, 2 * lt + 8));
                mma(ds[w][n], doa, word(KQT, 32, 8 * n + lg, 16 + 2 * lt), word(KQT, 32, 8 * n + lg, 24 + 2 * lt));
            }
            float zz[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            mma(zz[0], am, dua[0], dua[2]);
            mma(zz[1], am, dua[1], dua[3]);
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                *reinterpret_cast<unsigned*>(NZ + lg * D + 16 * slab + 8 * m + 2 * lt) = pack(zz[m][0], zz[m][1]) ^ 0x80008000u;
                *reinterpret_cast<unsigned*>(NZ + (lg + 8) * D + 16 * slab + 8 * m + 2 * lt) = pack(zz[m][2], zz[m][3]) ^ 0x80008000u;
            }
        }
        __syncthreads();                                        // NZ and Gam * dS whole
        // ---- DA over all value dimensions (every warp), dbeta (warp 0)
        float dra[2][2][4], dat[4][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) for (int n = 0; n < 2; ++n) for (int i = 0; i < 4; ++i) dra[m][n][i] = 0.f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) dat[n][i] = 0.f;
        #pragma unroll
        for (int x = 0; x < NX; ++x) {
            unsigned anz[4], ado[4], aus[4];
            left_rows(anz, NZ, D, 16 * x, lg, lt);
            left_rows(ado, DO, D, 16 * x, lg, lt);
            left_rows(aus, US, D, 16 * x, lg, lt);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const unsigned b0 = word(US, D, 8 * n + lg, 16 * x + 2 * lt), b1 = word(US, D, 8 * n + lg, 16 * x + 8 + 2 * lt);
                mma(dra[0][n], anz, b0, b1);
                mma(dra[1][n], ado, b0, b1);
                mma(dat[n], aus, word(NZ, D, 8 * n + lg, 16 * x + 2 * lt), word(NZ, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
                mma(dat[2 + n], aus, word(DO, D, 8 * n + lg, 16 * x + 2 * lt), word(DO, D, 8 * n + lg, 16 * x + 8 + 2 * lt));
            }
        }
        if (q == 0 && lt == (lg >> 1)) {
            dbeta[(n0 + lg) * H + h] = -dra[0][0][lg & 1] / fmaxf(BE[lg] * BE[lg], 1e-30f);
            dbeta[(n0 + lg + 8) * H + h] = -dra[0][1][(lg & 1) + 2] / fmaxf(BE[lg + 8] * BE[lg + 8], 1e-30f);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) for (int i = 0; i < 4; ++i) {
            const int r = lg + 8 * (i >> 1), j = 8 * n + 2 * lt + (i & 1);
            if (j >= r) dra[0][n][i] = 0.f;
            if (j > r) dra[1][n][i] = 0.f;
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) for (int i = 0; i < 4; ++i) {
            const int j = lg + 8 * (i >> 1), r = 8 * n + 2 * lt + (i & 1);
            if (r < C ? j >= r : j > r - C) dat[n][i] = 0.f;
        }
        // ---- the gradient of kt for this warp's key tiles q NQ .. : u (Gam * dS)^T + DA^T [kb; qb]
        {
            float x1[NQ][4];
            #pragma unroll
            for (int n = 0; n < NQ; ++n) for (int i = 0; i < 4; ++i) x1[n][i] = 0.f;
            #pragma unroll
            for (int x = 0; x < NX; ++x) {
                unsigned aus[4];
                left_rows(aus, US, D, 16 * x, lg, lt);
                #pragma unroll
                for (int n = 0; n < NQ; ++n) {
                    unsigned b0, b1;
                    state_cols<D>(SB, x, NQ * q + n, lg, lt, b0, b1);
                    mma(x1[n], aus, b0, b1);
                }
            }
            #pragma unroll
            for (int sx = 0; sx < 2; ++sx) {
                unsigned a[4];
                as_left(a, dat[2 * sx], dat[2 * sx + 1]);
                #pragma unroll
                for (int n = 0; n < NQ; ++n) {
                    const int kn = NQ * q + n;
                    mma(x1[n], a, word(KQT, 32, 8 * kn + lg, 16 * sx + 2 * lt), word(KQT, 32, 8 * kn + lg, 16 * sx + 8 + 2 * lt));
                }
            }
            #pragma unroll
            for (int n = 0; n < NQ; ++n) {
                const int kn = NQ * q + n;
                *reinterpret_cast<unsigned*>(XB + lg * D + 8 * kn + 2 * lt) = pack(x1[n][0], x1[n][1]);
                *reinterpret_cast<unsigned*>(XB + (lg + 8) * D + 8 * kn + 2 * lt) = pack(x1[n][2], x1[n][3]);
            }
        }
        cp_wait<1>();                                           // S0
        __syncthreads();
        // ---- the gradient of [kb; qb] for this warp's key tiles: NZO S0^T + DA kt
        {
            unsigned adr[2][4];
            as_left(adr[0], dra[0][0], dra[0][1]);
            as_left(adr[1], dra[1][0], dra[1][1]);
            float w1[2][NQ][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m) for (int n = 0; n < NQ; ++n) for (int i = 0; i < 4; ++i) w1[m][n][i] = 0.f;
            if (c > 0) {
                #pragma unroll
                for (int x = 0; x < NX; ++x) {
                    unsigned anz[4], ado[4];
                    left_rows(anz, NZ, D, 16 * x, lg, lt);
                    left_rows(ado, DO, D, 16 * x, lg, lt);
                    #pragma unroll
                    for (int n = 0; n < NQ; ++n) {
                        unsigned b0, b1;
                        state_cols<D>(SB2, x, NQ * q + n, lg, lt, b0, b1);
                        mma(w1[0][n], anz, b0, b1);
                        mma(w1[1][n], ado, b0, b1);
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < NQ; ++n) {
                const int kk = 8 * (NQ * q + n);
                const unsigned b0 = word(KTT, 16, kk + lg, 2 * lt), b1 = word(KTT, 16, kk + lg, 2 * lt + 8);
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma(w1[m][n], adr[m], b0, b1);
                    *reinterpret_cast<unsigned*>(WB + (16 * m + lg) * D + kk + 2 * lt) = pack(w1[m][n][0], w1[m][n][1]);
                    *reinterpret_cast<unsigned*>(WB + (16 * m + lg + 8) * D + kk + 2 * lt) = pack(w1[m][n][2], w1[m][n][3]);
                }
            }
        }
        __syncthreads();                                        // WB, XB whole
        unstage_q<D, QW>(dkb, WB, n0, W, h * D, lane, 0u, q);
        unstage_q<D, QW>(dqb, WB + C * D, n0, W, h * D, lane, 0u, q);
        unstage_q<D, QW>(dkt, XB, n0, W, h * D, lane, 0u, q);
        unstage_q<D, QW>(dv, NZ, n0, W, h * D, lane, 0x80008000u, q);
    }
}

#include "segments.cu"

}  // namespace kda

extern "C" {


// The kernels around the recurrence: K<columns of a row / 32, D, columns per lane and pass>, 16 rows per warp, blocks of
// two warps (measured on the GH200: the columns per pass as given here, row loops unrolled 4 times).
#define KDA_EL(K, V768, ok, ...) { \
    if (!(ok)) return -3; \
    dim3 grid(grid_for(N, kda::C, 2)), block(64); \
    if (d == 768 && D == 64) kda::K<24, 64, V768><<<grid, block>>>(__VA_ARGS__); \
    else if (d == 768 && D == 32) kda::K<24, 32, V768><<<grid, block>>>(__VA_ARGS__); \
    else if (d == 1024 && D == 64) kda::K<32, 64, V768><<<grid, block>>>(__VA_ARGS__); \
    else if (d == 1024 && D == 128) kda::K<32, 128, V768><<<grid, block>>>(__VA_ARGS__); \
    else if (d == 1280 && D == 128) kda::K<40, 128, V768><<<grid, block>>>(__VA_ARGS__); \
    else if (d == 128 && D == 32) kda::K<4, 32, 4><<<grid, block>>>(__VA_ARGS__); \
    else return -1; \
    CHECK(); }

int moek_kda_conv_bwd(const bf16* DY, const float* taps, bf16* dP, int N, int T, int d, int D, const unsigned char* rs)
    KDA_EL(conv_bwd_k, 4, N % kda::C == 0 && T % kda::C == 0, DY, taps, dP, N, T, rs)

int moek_kda_out(const bf16* O, const bf16* GLG, const float* gb, const float* on, bf16* Y, float* RO, int N, int d, int D, float eps)
    KDA_EL(out_fwd_k, 8, N % kda::C == 0, O, GLG, gb, on, Y, RO, N, eps)

int moek_kda_out_bwd(const bf16* dY, const bf16* O, const bf16* GLG, const float* RO, const float* gb, const float* on,
                     bf16* dO, bf16* dGL, float* pgb, float* pon, int N, int d, int D)
    KDA_EL(out_bwd_k, 4, N % kda::C == 0, dY, O, GLG, RO, gb, on, dO, dGL, pgb, pon, N)

int moek_kda_prep(const bf16* P, const bf16* F, const bf16* BL, const float* taps, const float* ealog, const float* dt,
                   bf16* QB, bf16* KB, bf16* KT, bf16* V, float* GAMC, float* BETA, float* RQ, float* RK,
                   int N, int T, int d, int D, int blw, int boff, float floor, float eps, const unsigned char* rs)
    KDA_EL(prep_k, 4, N % kda::C == 0 && T % kda::C == 0, P, F, BL, taps, ealog, dt, QB, KB, KT, V, GAMC, BETA, RQ, RK, N, T, blw, boff, floor, eps, rs)

int moek_kda_prep_bwd(const bf16* P, const bf16* F, const float* RQ, const float* RK, const float* BETA, const float* GAMC,
                      const bf16* dQB, const bf16* dKB, const bf16* dKT, const bf16* dV, const float* HC, const float* dBETA,
                      const float* taps, const float* ealog, const float* dt, bf16* DY, bf16* DF, float* DBL, bf16* DGAM, float* ptaps,
                      float* pdt, float* palog, int N, int T, int d, int D, float floor, const unsigned char* rs)
    KDA_EL(prep_bwd_k, 4, N % kda::C == 0 && T % kda::C == 0, P, F, RQ, RK, BETA, GAMC, dQB, dKB, dKT, dV, HC, dBETA, taps, ealog, dt, DY, DF, DBL, DGAM, ptaps, pdt, palog, N, T, floor, rs)

// Aq and M of every chunk (D = 128): TRANS 0 for kda_fwd, 1 for kda_bwd
int moek_kda_chunkmat(const bf16* qb, const bf16* kb, const bf16* kt, const float* beta, bf16* mats, int rows, int T, int H, int D, int trans) {
    if (T % kda::C || D != 128) return -3;
    const long long items = (long long)rows * H * (T / kda::C);
    dim3 grid((unsigned)((items + kda::CM_W - 1) / kda::CM_W)), block(32 * kda::CM_W);
    if (trans) kda::chunkmat_k<128, 1><<<grid, block>>>(qb, kb, kt, beta, mats, T, H, items);
    else kda::chunkmat_k<128, 0><<<grid, block>>>(qb, kb, kt, beta, mats, T, H, items);
    CHECK();
}

// Heads of 128, forward: 8 warps per chain when a micro-batch has fewer chains (rows x heads) than this, 4 otherwise
// (the backward always 4; both lay out the state checkpoints alike). 29 Nov, 4,096 tokens, 8 heads: 64 chains (the
// looped model's micro-batches of 8 rows) forward 1.15 ms with 8 warps against 1.30 with 4, backward 3.70 against 2.93;
// 128 chains with 4: 1.39 and 3.01 (scripts/check_kda.py time=8,16 d128). A chain is a serial recurrence: with half
// the chains the time hardly falls.
static int g_kda_qw8_below = 100;
void moek_kda_set_qw8(int below) { g_kda_qw8_below = below; }

int moek_kda_fwd(const bf16* qb, const bf16* kb, const bf16* kt, const bf16* v, const float* gamc, const float* beta,
                  const bf16* mats, bf16* o, bf16* u, bf16* ckpt, int rows, int T, int H, int D, const unsigned char* rs) {
    if (T % kda::C) return -3;
    if (rs != nullptr && D != 128) return -2;          // documents within a row (rs): only the kernels for heads of 128
    dim3 grid(rows * H), block(32);
    if (D == 128 && rows * H < g_kda_qw8_below) {
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(kda::fwd4_k<128, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kda::Fwd4Mem<128, 8>::SIZE);
            attr = true;
        }
        kda::fwd4_k<128, 8><<<grid, dim3(256), kda::Fwd4Mem<128, 8>::SIZE>>>(qb, kb, kt, v, gamc, mats, o, u, ckpt, T, H, rs);
        CHECK();
    }
    if (D == 128) {                    // a block of QW warps per chain
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(kda::fwd4_k<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kda::Fwd4Mem<128, 4>::SIZE);
            attr = true;
        }
        kda::fwd4_k<128, 4><<<grid, dim3(128), kda::Fwd4Mem<128, 4>::SIZE>>>(qb, kb, kt, v, gamc, mats, o, u, ckpt, T, H, rs);
        CHECK();
    }
    if (D == 64) kda::fwd_k<64><<<grid, block, kda::FwdMem<64>::SIZE>>>(qb, kb, kt, v, gamc, beta, o, u, ckpt, T, H);
    else if (D == 32) kda::fwd_k<32><<<grid, block, kda::FwdMem<32>::SIZE>>>(qb, kb, kt, v, gamc, beta, o, u, ckpt, T, H);
    else return -1;
    CHECK();
}

int moek_kda_bwd(const bf16* qb, const bf16* kb, const bf16* kt, const float* gamc, const float* beta, const bf16* u,
                  const bf16* ckpt, const bf16* dout, const bf16* mats, bf16* dqb, bf16* dkb, bf16* dkt, bf16* dv, float* dbeta, float* hc,
                  int rows, int T, int H, int D, const unsigned char* rs) {
    if (T % kda::C) return -3;
    if (rs != nullptr && D != 128) return -2;
    dim3 grid(rows * H), block(32);
    if (D == 128) {                    // a block of QW warps per chain, more than the 48 KB of shared memory of the default
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(kda::bwd4_k<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kda::Bwd4Mem<128, 4>::SIZE);
            attr = true;
        }
        kda::bwd4_k<128, 4><<<grid, dim3(128), kda::Bwd4Mem<128, 4>::SIZE>>>(qb, kb, kt, gamc, beta, u, ckpt, dout, mats, dqb, dkb, dkt, dv, dbeta, hc, T, H, rs);
        CHECK();
    }
    if (D == 64) kda::bwd_k<64><<<grid, block, kda::BwdMem<64>::SIZE>>>(qb, kb, kt, gamc, beta, u, ckpt, dout, dqb, dkb, dkt, dv, dbeta, hc, T, H);
    else if (D == 32) kda::bwd_k<32><<<grid, block, kda::BwdMem<32>::SIZE>>>(qb, kb, kt, gamc, beta, u, ckpt, dout, dqb, dkb, dkt, dv, dbeta, hc, T, H);
    else return -1;
    CHECK();
}

// Segmented KDA. The original d=128 backward uses 4 cooperating warps,
// with different storage from the single warp d=64 kernel.
int moek_seg_fwd(const bf16* qb, const bf16* kb, const bf16* kt, const bf16* v, const float* gamc, const bf16* mats,
                 bf16* o, bf16* u, bf16* ckpt, float4* seeds, int rows, int T, int H, int span, const unsigned char* rs) {
    if (T % 16 || span <= 0) return -3;
    int ns = (T/16+span-1)/span;
    if (ckpt)
        kda::seg::chain_k<kda::seg::REPLAY><<<dim3(rows*H,ns),256>>>(qb,kb,kt,v,gamc,mats,o,u,ckpt,seeds,T,H,span,ns,rs);
    else
        kda::seg::chain_k<kda::seg::FORWARD><<<rows*H,256>>>(qb,kb,kt,v,gamc,mats,o,u,ckpt,seeds,T,H,span,ns,rs);
    CHECK();
}

int moek_seg_bwd(const bf16* qb, const bf16* kb, const bf16* kt, const float* gamc, const float* beta, const bf16* u,
                 const bf16* ckpt, const bf16* dout, const bf16* mats, bf16* dqb, bf16* dkb, bf16* dkt, bf16* dv,
                 float* dbeta, float* hc, float4* seeds, int rows, int T, int H, int span, const unsigned char* rs) {
    if (T % 16 || span <= 0) return -3;
    int ns = (T/16+span-1)/span;
    if (ns>1)
        kda::seg::chain_k<kda::seg::REVERSE><<<rows*H,256>>>(qb,kb,kt,dout,gamc,mats,nullptr,nullptr,nullptr,seeds,T,H,span,ns,rs);
    kda::seg::adjoint_k<<<dim3(rows*H,ns),256>>>(qb,kb,kt,gamc,beta,u,ckpt,dout,mats,dqb,dkb,dkt,dv,dbeta,hc,seeds,T,H,span,rs);
    CHECK();
}

}  // extern "C"
