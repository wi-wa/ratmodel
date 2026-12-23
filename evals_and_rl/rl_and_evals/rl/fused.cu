// The decode step of rl/sampler2.py as a few kernels per sublayer (one token per row). bf16 where the trainer has bf16
// (activations between sublayers, q/k/v, expert inputs and outputs), fp32 inside.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 bf;
typedef unsigned long long ull;
#define F2B(x) __float2bfloat16(x)
#define B2F(x) __bfloat162float(x)
#define D 128
#define CH 16
__device__ __forceinline__ float rnd(float x) { return B2F(F2B(x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }
// sum of v over the block (every thread calls it; nw warps); sh: 32 shared floats
__device__ __forceinline__ float bsum(float v, float* sh, int nw)
{
    v = wsum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sh[i];
    __syncthreads();
    return t;
}

// ---- first source: the token's embedding at unit rms (bf16), and its unit-rms copy
__global__ void emb_k(const bf* wte, const long long* tok, float* raw, float* nrm, float eps, int d)
{
    int b = blockIdx.x, t = threadIdx.x; __shared__ float sh[32];
    float x = B2F(wte[(size_t)tok[b] * d + t]);
    float ss = bsum(x * x, sh, d >> 5);
    x = rnd(x * rsqrtf(ss / d + eps));
    raw[(size_t)b * d + t] = x;
    ss = bsum(x * x, sh, d >> 5);
    nrm[(size_t)b * d + t] = x * rsqrtf(ss / d + eps);
}
// ---- depth mix over n sources + pre-norm: u (bf16), u32 (the same values in fp32, optional)
__global__ void mix_k(const float* nrm, const float* raw, int n, const float* q, const float* gain, float eps, bf* u, float* u32,
                      int B, int d)
{
    int b = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, nw = d >> 5;
    __shared__ float shw[16][32], lgs[16], sh[32];
    size_t st = (size_t)B * d, o = (size_t)b * d + t;
    float qt = q[t];
    for (int s = 0; s < n; s++) {
        float v = wsum(nrm[s * st + o] * qt);
        if (lane == 0) shw[s][w] = v;
    }
    __syncthreads();
    if (t < n) { float a = 0.f; for (int i = 0; i < nw; i++) a += shw[t][i]; lgs[t] = a; }
    __syncthreads();
    if (t == 0) {
        float m = -1e30f, z = 0.f;
        for (int s = 0; s < n; s++) m = fmaxf(m, lgs[s]);
        for (int s = 0; s < n; s++) { lgs[s] = expf(lgs[s] - m); z += lgs[s]; }
        for (int s = 0; s < n; s++) lgs[s] /= z;
    }
    __syncthreads();
    float h = 0.f;
    for (int s = 0; s < n; s++) h += lgs[s] * raw[s * st + o];
    float ss = bsum(h * h, sh, nw);
    float v = h * rsqrtf(ss / d + eps) * gain[t];
    u[o] = F2B(v);
    if (u32) u32[o] = rnd(v);
}
// ---- partial sum of the block's sublayer outputs (bf16) and its source copies
__global__ void acc_k(bf* partial, const bf* out, int first, float* raw, float* nrm, float eps, int d)
{
    int b = blockIdx.x, t = threadIdx.x; __shared__ float sh[32];
    size_t o = (size_t)b * d + t;
    float x = first ? B2F(out[o]) : rnd(B2F(partial[o]) + B2F(out[o]));
    partial[o] = F2B(x);
    raw[o] = x;
    float ss = bsum(x * x, sh, d >> 5);
    nrm[o] = x * rsqrtf(ss / d + eps);
}

// ---- a KDA layer after its projections: convolution, SiLU, unit length, decay, the recurrence, output norm and gate.
// A block per (row, head), 1024 threads: thread (chunk of 16 key rows, value column) holds 16 state values in registers.
__global__ void kda_k(float* S, const bf* proj, const bf* f, const bf* gl, float* hist, const float* taps, const float* alog,
                      const float* dt, const float* gb, const float* on, bf* y, const int* live, int Hd, int d, int PW, float floor_, float eps)
{
    int blk = blockIdx.x, b = blk / Hd, h = blk % Hd, e = threadIdx.x & (D - 1), c = threadIdx.x >> 7;
    int lv = live[b];                                          // 0: the slot waits (a tool is running) or is over: its state stays
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float* Sb = S + (size_t)blk * D * D;
    __shared__ float kd[D], qd[D], egs[D], bk[D], rr[D], vv[D], pa[D / CH][D], pc[D / CH][D], s1[4], s2[4], bkq_s;
    float qv = 0.f, kv = 0.f, vn = 0.f, eg = 0.f, beta = 0.f;
    int ch = h * D + e;
    if (c == 0) {
        const bf* pr = proj + (size_t)b * PW;
        float* hs = hist + (size_t)b * 9 * d;
        float val[3];
        for (int sec = 0; sec < 3; sec++) {
            int ix = sec * d + ch;
            float nw = B2F(pr[ix]);
            const float* tp = taps + (size_t)ix * 4;
            float h0 = hs[ix], h1 = hs[3 * d + ix], h2 = hs[6 * d + ix];
            float cv = h0 * tp[0]; cv += h1 * tp[1]; cv += h2 * tp[2]; cv += nw * tp[3];
            if (lv) { hs[ix] = h1; hs[3 * d + ix] = h2; hs[6 * d + ix] = nw; }
            val[sec] = cv * sigm(cv);
        }
        qv = val[0]; kv = val[1]; vn = rnd(val[2]);
        float a = wsum(qv * qv), bq = wsum(kv * kv);
        if (lane == 0) { s1[w] = a; s2[w] = bq; }
        eg = expf(floor_ * sigm(expf(alog[h]) * (B2F(f[(size_t)b * d + ch]) + dt[ch])));
        beta = sigm(B2F(pr[3 * d + 2 * D + h]));
    }
    __syncthreads();
    if (c == 0) {
        qv = rnd(qv * rsqrtf(s1[0] + s1[1] + s1[2] + s1[3] + eps));
        kv = rnd(kv * rsqrtf(s2[0] + s2[1] + s2[2] + s2[3] + eps));
    }
    __syncthreads();
    if (c == 0) {
        float a = wsum(kv * qv);
        if (lane == 0) s1[w] = a;
        egs[e] = eg; kd[e] = kv * eg; qd[e] = qv * eg; bk[e] = beta * kv; vv[e] = vn;
    }
    __syncthreads();
    if (threadIdx.x == 0) bkq_s = beta * (s1[0] + s1[1] + s1[2] + s1[3]);
    float s[CH], a = 0.f, cc = 0.f;
    for (int j = 0; j < CH; j++) {
        int dd = c * CH + j;
        s[j] = Sb[dd * D + e];
        a += kd[dd] * s[j]; cc += qd[dd] * s[j];
    }
    pa[c][e] = a; pc[c][e] = cc;
    __syncthreads();
    float o = 0.f;
    if (c == 0) {
        a = 0.f; cc = 0.f;
        for (int i = 0; i < D / CH; i++) { a += pa[i][e]; cc += pc[i][e]; }
        float r = vv[e] - a;
        rr[e] = r;
        o = cc + bkq_s * r;
        float so = wsum(o * o);
        if (lane == 0) s2[w] = so;
    }
    __syncthreads();
    float r = rr[e];
    for (int j = 0; j < CH; j++) {
        int dd = c * CH + j;
        if (lv) Sb[dd * D + e] = egs[dd] * s[j] + bk[dd] * r;
    }
    if (c == 0) {
        float ms = (s2[0] + s2[1] + s2[2] + s2[3]) / D;
        y[(size_t)b * d + ch] = F2B(o * rsqrtf(ms + eps) * on[e] * sigm(B2F(gl[(size_t)b * d + ch]) + gb[ch]));
    }
}

// ---- a grouped-query attention layer after its projections [q d | k kvd | v kvd | value gates Hk | query gates H]:
// RoPE, QK-norm, value gate, the new key and value stored, attention over the row's positions 0..pos, query gate.
// A block per (row, key/value head), 8 warps: a warp takes every 8th position, a lane 4 of the 128 dimensions.
__global__ void attn_k(const bf* proj, bf* K, bf* V, const int* pos, const float* cosT, const float* sinT, const float* scale,
                       bf* out, int Hk, int Lmax, int PW, int d, int kvd, float eps)
{
    int blk = blockIdx.x, b = blk / Hk, g = blk % Hk, tid = threadIdx.x, e = tid & (D - 1), lane = tid & 31, w = tid >> 5;
    int half = D / 2, p = pos[b], H = d / D;
    const bf* pr = proj + (size_t)b * PW;
    bf* Kb = K + ((size_t)b * Hk + g) * Lmax * D;
    bf* Vb = V + ((size_t)b * Hk + g) * Lmax * D;
    __shared__ float qs[4][D], sacc[8][4][D], sz[8][4], tmp[4];
    float cs = cosT[(size_t)p * half + (e & (half - 1))], sn = sinT[(size_t)p * half + (e & (half - 1))];
    for (int hq = 0; hq < 5; hq++) {                               // 0..3: the four query heads; 4: the key
        float x = 0.f;
        if (tid < D) {
            const bf* src = hq < 4 ? pr + (g * 4 + hq) * D : pr + d + g * D;
            float lo = B2F(src[e & (half - 1)]), hi = B2F(src[(e & (half - 1)) + half]);
            x = e < half ? lo * cs - hi * sn : lo * sn + hi * cs;
            float ss = wsum(x * x);
            if (lane == 0) tmp[w] = ss;
        }
        __syncthreads();
        if (tid < D) {
            float r = rsqrtf((tmp[0] + tmp[1] + tmp[2] + tmp[3]) / D + eps);
            if (hq < 4) qs[hq][e] = rnd(x * r * scale[g * 4 + hq]);
            else {
                Kb[(size_t)p * D + e] = F2B(x * r);
                Vb[(size_t)p * D + e] = F2B(B2F(pr[d + kvd + g * D + e]) * sigm(B2F(pr[d + 2 * kvd + g])));
            }
        }
        __syncthreads();
    }
    float qr[4][4], acc[4][4], z[4], mx[4];
    const float isd = rsqrtf((float)D);
    for (int hq = 0; hq < 4; hq++) {
        z[hq] = 0.f; mx[hq] = fabsf(scale[g * 4 + hq]) * sqrtf((float)D);
        for (int i = 0; i < 4; i++) { qr[hq][i] = qs[hq][lane * 4 + i]; acc[hq][i] = 0.f; }
    }
    for (int j = w; j <= p; j += 8) {
        const bf* kj = Kb + (size_t)j * D + lane * 4;
        const bf* vj = Vb + (size_t)j * D + lane * 4;
        float k0 = B2F(kj[0]), k1 = B2F(kj[1]), k2 = B2F(kj[2]), k3 = B2F(kj[3]);
        float v0 = B2F(vj[0]), v1 = B2F(vj[1]), v2 = B2F(vj[2]), v3 = B2F(vj[3]);
        for (int hq = 0; hq < 4; hq++) {
            float dt = wsum(qr[hq][0] * k0 + qr[hq][1] * k1 + qr[hq][2] * k2 + qr[hq][3] * k3);
            float wt = expf(dt * isd - mx[hq]);
            z[hq] += wt;
            acc[hq][0] += wt * v0; acc[hq][1] += wt * v1; acc[hq][2] += wt * v2; acc[hq][3] += wt * v3;
        }
    }
    for (int hq = 0; hq < 4; hq++) {
        for (int i = 0; i < 4; i++) sacc[w][hq][lane * 4 + i] = acc[hq][i];
        if (lane == 0) sz[w][hq] = z[hq];
    }
    __syncthreads();
    if (tid < D)
        for (int hq = 0; hq < 4; hq++) {
            float t = 0.f, zz = 0.f;
            for (int i = 0; i < 8; i++) { t += sacc[i][hq][e]; zz += sz[i][hq]; }
            out[(size_t)b * d + (g * 4 + hq) * D + e] = F2B(t / zz * sigm(B2F(pr[d + 2 * kvd + Hk + g * 4 + hq])));
        }
}

// ---- router: sigmoid scores, the k largest of score + bias, gates normalised over them. A block per row, E threads.
__global__ void route_k(const float* sc, const float* bias, int* idx, float* gate, int E, int k, int norm)
{
    int b = blockIdx.x, t = threadIdx.x;
    __shared__ float key[256], si_v[16]; __shared__ int si[16];
    float v = sigm(sc[(size_t)b * E + t]);
    float my = v + bias[t];
    key[t] = my;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < E; i++) { float kk = key[i]; rank += (kk > my) || (kk == my && i < t); }
    if (rank < k) { si[rank] = t; si_v[rank] = v; }
    __syncthreads();
    if (t < k) {
        float s = 0.f;
        for (int i = 0; i < k; i++) s += si_v[i];
        idx[b * k + t] = si[t];
        gate[b * k + t] = norm ? si_v[t] / s : si_v[t];
    }
}
// ---- where every (token, expert) pair goes: an expert's pairs fill consecutive tiles of R rows; a tile's product
// reads its expert's matrices through a pointer (cublasGemmBatchedEx). One block.
__global__ void plan_k(const int* idx, int P, int E, int R, int Tmax, int* posOf, ull* Aup, ull* Adn, ull wgu, ull sgu,
                       ull wd, ull sd, int* used, int* peak)
{
    int t = threadIdx.x;
    __shared__ int cnt[256], off[257], fill[256];
    if (t < E) { cnt[t] = 0; fill[t] = 0; }
    __syncthreads();
    for (int p = t; p < P; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (t <= E) {                                                  // off[t]: tiles of the experts before t
        int r = 0, ne = 0;
        for (int e = 0; e < t; e++) { r += (cnt[e] + R - 1) / R; ne += cnt[e] > 0; }
        off[t] = r;
        if (t == E) {
            if (peak && r > peak[0]) peak[0] = r;
            if (used) { used[0] = r; used[1] = ne; }
        }
    }
    __syncthreads();
    if (t < E)
        for (int tl = off[t]; tl < off[t + 1]; tl++) { Aup[tl] = wgu + (ull)t * sgu; Adn[tl] = wd + (ull)t * sd; }
    for (int tl = t; tl < Tmax; tl += blockDim.x)
        if (tl >= off[E]) { Aup[tl] = wgu; Adn[tl] = wd; }
    for (int p = t; p < P; p += blockDim.x) {
        int e = idx[p];
        posOf[p] = off[e] * R + atomicAdd(&fill[e], 1);
    }
}
__global__ void gather_k(const bf* u, const int* posOf, const float* gate, bf* X, float* Gt, int k, int d)
{
    int p = blockIdx.x, t = threadIdx.x, n = d / blockDim.x;
    const bf* src = u + (size_t)(p / k) * d;
    bf* dst = X + (size_t)posOf[p] * d;
    for (int i = 0; i < n; i++) dst[t * n + i] = src[t * n + i];
    if (t == 0) Gt[posOf[p]] = gate[p];
}
__global__ void swiglu_k(const bf* Hh, const float* Gt, bf* A, int h)
{
    int row = blockIdx.x, t = threadIdx.x;
    float g = B2F(Hh[(size_t)row * 2 * h + 2 * t]), up = B2F(Hh[(size_t)row * 2 * h + 2 * t + 1]);
    float a = rnd(rnd(g * sigm(g)) * up);
    A[(size_t)row * h + t] = F2B(a * Gt[row]);
}
__global__ void moeout_k(const bf* Y, const int* posOf, bf* out, int k, int d, int R, int tr)
{
    int b = blockIdx.x, t = threadIdx.x;
    float s = 0.f;
    for (int j = 0; j < k; j++) {
        int pos = posOf[b * k + j];
        s += tr ? B2F(Y[(size_t)(pos / R) * R * d + (size_t)t * R + pos % R]) : B2F(Y[(size_t)pos * d + t]);
    }
    out[(size_t)b * d + t] = F2B(s);
}

// ---- the tiles past the batched products' budget (rare): the same products on ordinary cores, only for tiles in use
__global__ void uptile_k(const ull* Aup, const bf* X, bf* Hh, const int* used, int T0, int R, int d, int h2)
{
    int tile = T0 + blockIdx.x, t = threadIdx.x;
    if (tile >= used[0]) return;
    const bf* W = (const bf*)Aup[tile];
    for (int rc = 0; rc < R; rc += 8) {
        float acc[8][2];
        int nr = R - rc < 8 ? R - rc : 8;
        for (int r = 0; r < 8; r++) { acc[r][0] = 0.f; acc[r][1] = 0.f; }
        for (int i = 0; i < d; i++) {
            float w0 = B2F(W[(size_t)i * h2 + 2 * t]), w1 = B2F(W[(size_t)i * h2 + 2 * t + 1]);
            for (int r = 0; r < nr; r++) {
                float x = B2F(X[((size_t)tile * R + rc + r) * d + i]);
                acc[r][0] += x * w0; acc[r][1] += x * w1;
            }
        }
        for (int r = 0; r < nr; r++) {
            Hh[((size_t)tile * R + rc + r) * h2 + 2 * t] = F2B(acc[r][0]);
            Hh[((size_t)tile * R + rc + r) * h2 + 2 * t + 1] = F2B(acc[r][1]);
        }
    }
}
__global__ void dntile_k(const ull* Adn, const bf* A, bf* Y, const int* used, int T0, int R, int d, int h, int tr)
{
    int tile = T0 + blockIdx.x, t = threadIdx.x;
    if (tile >= used[0]) return;
    const bf* W = (const bf*)Adn[tile];
    for (int rc = 0; rc < R; rc += 8) {
        float acc[8][4];
        int nr = R - rc < 8 ? R - rc : 8;
        for (int r = 0; r < 8; r++) for (int q = 0; q < 4; q++) acc[r][q] = 0.f;
        for (int j = 0; j < h; j++) {
            const bf* wj = W + (size_t)j * d + 4 * t;
            float w0 = B2F(wj[0]), w1 = B2F(wj[1]), w2 = B2F(wj[2]), w3 = B2F(wj[3]);
            for (int r = 0; r < nr; r++) {
                float a = B2F(A[((size_t)tile * R + rc + r) * h + j]);
                acc[r][0] += a * w0; acc[r][1] += a * w1; acc[r][2] += a * w2; acc[r][3] += a * w3;
            }
        }
        for (int r = 0; r < nr; r++)
            for (int q = 0; q < 4; q++) {
                int cc = 4 * t + q, row = rc + r;
                if (tr) Y[(size_t)tile * R * d + (size_t)cc * R + row] = F2B(acc[r][q]);
                else Y[((size_t)tile * R + row) * d + cc] = F2B(acc[r][q]);
            }
    }
}

// ---- sample a token per row from softmax(logits / temp) and its log-probability. The uniform number comes from a
// hash of (seed, step counter, row); the counter (one int on the device) goes up by one per call.
__device__ __forceinline__ ull mix64(ull z)
{ z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
__global__ void sample_k(const bf* logits, float itemp, ull seed, int* counter, long long* tok, float* lp, float* ent, int Vn)
{
    int b = blockIdx.x, t = threadIdx.x, nt = blockDim.x, per = (Vn + nt - 1) / nt, lane = t & 31, w = t >> 5, nw = nt >> 5;
    const bf* lg = logits + (size_t)b * Vn;
    __shared__ float cs[1024], sh[32], tgt; __shared__ int chunk;
    int lo = t * per, hi = lo + per < Vn ? lo + per : Vn;
    float m = -1e30f;
    for (int i = lo; i < hi; i++) m = fmaxf(m, B2F(lg[i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) sh[w] = m;
    __syncthreads();
    m = -1e30f;
    for (int i = 0; i < nw; i++) m = fmaxf(m, sh[i]);
    __syncthreads();
    float sm = 0.f, se = 0.f;
    for (int i = lo; i < hi; i++) { float sc = (B2F(lg[i]) - m) * itemp, e = expf(sc); sm += e; if (e > 0.f) se += e * sc; }
    cs[t] = sm;
    float z = bsum(sm, sh, nw);
    se = bsum(se, sh, nw);
    if (t == 0) ent[b] = logf(z) - se / z;                          // entropy of the distribution sampled from
    if (t == 0) {
        ull r = mix64(mix64(seed ^ ((ull)counter[0] << 32)) + (ull)b);
        float uu = (float)(r >> 40) * (1.0f / 16777216.0f);         // [0, 1)
        float want = uu * z, run = 0.f;
        int c = 0, last = 0;
        for (; c < nt; c++) { if (cs[c] > 0.f) last = c; if (run + cs[c] > want) break; run += cs[c]; }
        if (c == nt) { c = last; run = want; }                      // rounding: the last chunk that holds any mass
        chunk = c; tgt = want - run;
    }
    __syncthreads();
    if (t == chunk) {
        float run = 0.f; int pick = lo;
        for (int i = lo; i < hi; i++) {
            float pr = expf((B2F(lg[i]) - m) * itemp);
            if (pr > 0.f) pick = i;
            if (run + pr > tgt) break;
            run += pr;
        }
        tok[b] = pick;
        lp[b] = (B2F(lg[pick]) - m) * itemp - logf(z);
    }
}
__global__ void bump_k(int* counter) { counter[0] += 1; }

#define ST (cudaStream_t)stream
extern "C" {
int f_emb(const bf* wte, const long long* tok, float* raw, float* nrm, float eps, int B, int d, void* stream)
{ emb_k<<<B, d, 0, ST>>>(wte, tok, raw, nrm, eps, d); return (int)cudaGetLastError(); }
int f_mix(const float* nrm, const float* raw, int n, const float* q, const float* gain, float eps, bf* u, float* u32, int B, int d,
          void* stream)
{ mix_k<<<B, d, 0, ST>>>(nrm, raw, n, q, gain, eps, u, u32, B, d); return (int)cudaGetLastError(); }
int f_acc(bf* partial, const bf* out, int first, float* raw, float* nrm, float eps, int B, int d, void* stream)
{ acc_k<<<B, d, 0, ST>>>(partial, out, first, raw, nrm, eps, d); return (int)cudaGetLastError(); }
int f_kda(float* S, const bf* proj, const bf* f, const bf* gl, float* hist, const float* taps, const float* alog, const float* dt,
          const float* gb, const float* on, bf* y, const int* live, int B, int Hd, int d, int PW, float floor_, float eps, void* stream)
{ kda_k<<<B * Hd, 1024, 0, ST>>>(S, proj, f, gl, hist, taps, alog, dt, gb, on, y, live, Hd, d, PW, floor_, eps); return (int)cudaGetLastError(); }
int f_attn(const bf* proj, bf* K, bf* V, const int* pos, const float* cosT, const float* sinT, const float* scale, bf* out, int B,
           int Hk, int Lmax, int PW, int d, int kvd, float eps, void* stream)
{ attn_k<<<B * Hk, 256, 0, ST>>>(proj, K, V, pos, cosT, sinT, scale, out, Hk, Lmax, PW, d, kvd, eps); return (int)cudaGetLastError(); }
int f_route(const float* sc, const float* bias, int* idx, float* gate, int B, int E, int k, int norm, void* stream)
{ route_k<<<B, E, 0, ST>>>(sc, bias, idx, gate, E, k, norm); return (int)cudaGetLastError(); }
int f_plan(const int* idx, int P, int E, int R, int Tmax, int* posOf, ull* Aup, ull* Adn, ull wgu, ull sgu, ull wd, ull sd,
           int* used, int* peak, void* stream)
{ plan_k<<<1, 1024, 0, ST>>>(idx, P, E, R, Tmax, posOf, Aup, Adn, wgu, sgu, wd, sd, used, peak); return (int)cudaGetLastError(); }
int f_gather(const bf* u, const int* posOf, const float* gate, bf* X, float* Gt, int P, int k, int d, void* stream)
{ gather_k<<<P, 256, 0, ST>>>(u, posOf, gate, X, Gt, k, d); return (int)cudaGetLastError(); }
int f_swiglu(const bf* Hh, const float* Gt, bf* A, int rows, int h, void* stream)
{ swiglu_k<<<rows, h, 0, ST>>>(Hh, Gt, A, h); return (int)cudaGetLastError(); }
int f_moeout(const bf* Y, const int* posOf, bf* out, int B, int k, int d, int R, int tr, void* stream)
{ moeout_k<<<B, d, 0, ST>>>(Y, posOf, out, k, d, R, tr); return (int)cudaGetLastError(); }
int f_uptile(const ull* Aup, const bf* X, bf* Hh, const int* used, int T0, int n, int R, int d, int h2, void* stream)
{ uptile_k<<<n, h2 / 2, 0, ST>>>(Aup, X, Hh, used, T0, R, d, h2); return (int)cudaGetLastError(); }
int f_dntile(const ull* Adn, const bf* A, bf* Y, const int* used, int T0, int n, int R, int d, int h, int tr, void* stream)
{ dntile_k<<<n, d / 4, 0, ST>>>(Adn, A, Y, used, T0, R, d, h, tr); return (int)cudaGetLastError(); }
int f_sample(const bf* logits, float itemp, ull seed, int* counter, long long* tok, float* lp, float* ent, int B, int Vn, void* stream)
{ sample_k<<<B, 1024, 0, ST>>>(logits, itemp, seed, counter, tok, lp, ent, Vn); bump_k<<<1, 1, 0, ST>>>(counter); return (int)cudaGetLastError(); }
}
