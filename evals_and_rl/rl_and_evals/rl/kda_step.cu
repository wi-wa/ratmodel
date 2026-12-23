// One token of the KDA recurrence for every (row, head): the state S [D keys x D values] is read once and written once.
//   a = (e^g . S)^T k,  c = (e^g . S)^T q,  r = v - a,  o = c + beta (k.q) r,  S <- e^g . S + beta k r^T
// A block per (row, head), 1024 threads: thread (chunk of 16 key rows, value column) holds its 16 state values in registers.
#include <cuda_runtime.h>
#define D 128
#define CH 16
__global__ void kda_step_k(float* S, const float* q, const float* k, const float* v, const float* eg, const float* beta,
                           const float* bkq, float* o)
{
    int blk = blockIdx.x, e = threadIdx.x & (D - 1), c = threadIdx.x >> 7;
    float* Sb = S + (size_t)blk * D * D;
    size_t vo = (size_t)blk * D;
    __shared__ float kd[D], qd[D], egs[D], bk[D], rr[D], pa[D / CH][D], pc[D / CH][D];
    if (c == 0) {
        float g = eg[vo + e], kk = k[vo + e];
        egs[e] = g; kd[e] = kk * g; qd[e] = q[vo + e] * g; bk[e] = beta[blk] * kk;
    }
    __syncthreads();
    float s[CH], a = 0.f, cc = 0.f;
    for (int j = 0; j < CH; j++) {
        int d = c * CH + j;
        s[j] = Sb[d * D + e];
        a += kd[d] * s[j]; cc += qd[d] * s[j];
    }
    pa[c][e] = a; pc[c][e] = cc;
    __syncthreads();
    if (c == 0) {
        a = 0.f; cc = 0.f;
        for (int i = 0; i < D / CH; i++) { a += pa[i][e]; cc += pc[i][e]; }
        float r = v[vo + e] - a;
        rr[e] = r;
        o[vo + e] = cc + bkq[blk] * r;
    }
    __syncthreads();
    float r = rr[e];
    for (int j = 0; j < CH; j++) {
        int d = c * CH + j;
        Sb[d * D + e] = egs[d] * s[j] + bk[d] * r;
    }
}
extern "C" int kda_step(float* S, const float* q, const float* k, const float* v, const float* eg, const float* beta,
                        const float* bkq, float* o, int nblk, void* stream)
{
    kda_step_k<<<nblk, 1024, 0, (cudaStream_t)stream>>>(S, q, k, v, eg, beta, bkq, o);
    return (int)cudaGetLastError();
}
