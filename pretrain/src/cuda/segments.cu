// Included inside namespace kda. D = 128. Do not compose approximate affine maps:
// the bf16 roundings inside the state update make that a different recurrence.
// Instead the ordinary forward gives us exact restart points for the recompute
// pass. In reverse only dS has to cross a boundary. Its stitch doesn't need S,
// u, beta, or any of the reductions over value dimensions.
namespace seg {
constexpr int D = 128, M = 16 * D;
struct alignas(16) Frame {
    bf16 q[M], k[M], t[M], v[M], mat[512];
    float decay[D];
};
static_assert(2 * sizeof(Frame) <= 37888);

// XOR the vector column with the low 3 bits of the row. An 8x8 b16 matrix
// then occupies eight banks of 16 bytes with no bank collisions.
__device__ __forceinline__ int offset(int row, int vec) {
    return row * D + ((vec ^ (row & 7)) * 8);
}

// Right operands, m16n8k16 in pairs. Direct: two groups of 8 tokens,
// 16 contiguous keys. Transposed: two groups of 8 keys, 16 tokens.
// The transposed left operand V^T has its middle two fragments exchanged.
template<bool Trans, bool Left=false>
__device__ __forceinline__ void tile(unsigned *a, const bf16 *p, int x, int lane) {
    const int row = (lane & 7) + ((Trans && !Left) ? (lane & 8) : ((lane >> 1) & 8));
    const int vec = 2*x + ((Trans && !Left) ? (lane >> 4) : ((lane >> 3) & 1));
    unsigned addr = __cvta_generic_to_shared(p + offset(row, vec));
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void store_t(bf16 *p, const unsigned *a, int x, int lane) {
#if __CUDA_ARCH__ >= 900
    unsigned addr = __cvta_generic_to_shared(p + offset((lane & 7) + ((lane >> 1) & 8), 2*x + ((lane >> 3) & 1)));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(addr), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
#else
    #pragma unroll
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++)
        p[offset(8*(i/2) + 2*(lane&3) + j, 2*x + i%2) + lane/4] = bf16(a[i] >> (16*j));
#endif
}

__device__ __forceinline__ void small(float c[2][4], unsigned *a, const bf16 *m, int g, int t) {
    #pragma unroll
    for (int n = 0; n < 2; ++n)
        mma(c[n], a, word(m, 16, 8*n + g, 2*t), word(m, 16, 8*n + g, 2*t+8));
}

// Restart tensor: [chain][internal boundary][value slab][8-key tile][lane][4].
__device__ __forceinline__ long long boundary(int chain, int nseg, int idx, int slab, int lane) {
    return ((((long long)chain * (nseg-1) + idx) * 8 + slab) * 16) * 32 + lane;
}

enum Mode { FORWARD, REPLAY, REVERSE };
template<Mode mode>
__global__ void __launch_bounds__(256) chain_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb,
        const bf16* __restrict__ kt, const bf16* __restrict__ v, const float* __restrict__ gamc,
        const bf16* __restrict__ mats, bf16* __restrict__ o, bf16* __restrict__ u, bf16* __restrict__ ck,
        float4* __restrict__ seeds, int T, int H, int span, int nseg, const unsigned char* __restrict__ rs) {
    constexpr bool rev = mode == REVERSE, replay = mode == REPLAY;
    const int chain = blockIdx.x, h = chain % H, W = H*D, NC = T/C;
    const int part = blockIdx.y, begin = replay ? part*span : 0, end = replay ? min(NC,begin+span) : NC;
    const int tid = threadIdx.x, lane = tid & 31, g = lane/4, t = lane%4, slab = tid/32;
    const int row = tid/16, col = tid%16, off = offset(row,col);
    const long long base = (long long)(chain/H) * T;
    __shared__ Frame frames[2];
    auto fetch = [&](int c) {
        Frame &f = frames[c&1];
        const long long src = (base + c*C + row)*W + h*D + 8*col;
        cp16(f.q+off, qb+src);
        cp16(f.k+off, kb+src);
        cp16(f.t+off, kt+src);
        cp16(f.v+off, v+src);
        if (tid < 32) cp16(f.decay + tid*4, gamc + (base/C+c)*W + h*D + tid*4);
        if (tid < 64) cp16(f.mat + tid*8, mats + ((long long)chain*NC+c)*512 + tid*8);
        cp_commit();
    };
    fetch(rev ? end-1 : begin);
    float s[16][4] = {};
    if (replay && part > 0) {
        const float4* in = seeds + boundary(chain,nseg,part-1,slab,lane);
        #pragma unroll
        for (int n=0; n<16; ++n) {
            float4 r = in[32*n];
            s[n][0]=r.x; s[n][1]=r.y; s[n][2]=r.z; s[n][3]=r.w;
        }
    }
    int edge = rev ? (nseg-1)*span : span, index = rev ? nseg-2 : 0;
    for (int c=rev ? end-1 : begin; rev ? c>=begin : c<end; c+=rev ? -1 : 1) {
        if (rev ? c>begin : c+1<end) {
            fetch(rev ? c-1 : c+1);
            cp_wait<1>();
        } else cp_wait<0>();
        Frame &f = frames[c&1];
        const bool reset = rs && c+1<NC && rs[base/C+c+1];
        __syncthreads();
        unsigned va[4];
        tile<true,true>(va,f.v,slab,lane);
        float r[2][4] = {}, out[2][4] = {};
        #pragma unroll
        for (int x=0; x<8; ++x) {
            if constexpr (rev) {
                #pragma unroll
                for (int j=0; j<2; ++j) for (int i=0; i<4; ++i) {
                    int n = 2*x+j;
                    s[n][i] = reset ? 0.f : s[n][i]*f.decay[8*n+2*t+(i&1)];
                }
            }
            unsigned a[4], b[4];
            as_left(a,s[2*x],s[2*x+1]);
            tile<false>(b,rev ? f.t : f.k,x,lane);
            mma(r[0],a,b[0],b[1]); mma(r[1],a,b[2],b[3]);
            if constexpr (!rev) {
                tile<false>(b,f.q,x,lane);
                mma(out[0],a,b[0],b[1]); mma(out[1],a,b[2],b[3]);
            }
        }
        if constexpr (rev) {
            small(r,va,f.mat,g,t);
        } else {
            #pragma unroll
            for (int m=0; m<2; ++m) for (int i=0; i<4; ++i) {
                unsigned w = va[2*m+i/2];
                float v0 = __uint_as_float(i%2 ? w&0xffff0000u : w<<16);
                r[m][i] = v0 - r[m][i];
            }
        }
        unsigned a[4], z[4];
        as_left(a,r[0],r[1]);
        float inner[2][4] = {};
        small(inner,a,f.mat+256,g,t);
        as_left(z,inner[0],inner[1]);
        if constexpr (rev) {
            #pragma unroll
            for (int i=0; i<4; ++i) z[i] ^= 0x80008000u;
        } else {
            small(out,z,f.mat,g,t);
            unsigned oa[4];
            as_left(oa,out[0],out[1]);
            // Each warp owns its value slab in v. The k tile is shared
            // between warps, so wait for readers before using it for u.
            store_t(f.v,oa,slab,lane);
            if constexpr (replay) {
                __syncthreads();
                store_t(f.k,z,slab,lane);
            }
        }
        #pragma unroll
        for (int x=0; x<8; ++x) {
            unsigned b[4];
            tile<true>(b,rev ? f.k : f.t,x,lane);
            mma(s[2*x],z,b[0],b[1]); mma(s[2*x+1],z,b[2],b[3]);
            if constexpr (rev) {
                tile<true>(b,f.q,x,lane);
                mma(s[2*x],va,b[0],b[1]); mma(s[2*x+1],va,b[2],b[3]);
            } else {
                #pragma unroll
                for (int j=0; j<2; ++j) for (int i=0; i<4; ++i) {
                    int n = 2*x+j;
                    s[n][i] = reset ? 0.f : s[n][i]*f.decay[8*n+2*t+(i&1)];
                }
            }
        }
        if constexpr (replay) {
            if (c+1<NC) {
                unsigned *dst = reinterpret_cast<unsigned*>(ck + ((long long)chain*NC+c+1)*D*D);
                #pragma unroll
                for (int n=0; n<16; ++n) {
                    dst[(slab*16+n)*64+lane] = pack(s[n][0],s[n][1]);
                    dst[(slab*16+n)*64+lane+32] = pack(s[n][2],s[n][3]);
                }
            }
        } else if (rev ? c==edge && c>0 : c+1==edge && c+1<NC) {
            float4* dest = seeds + boundary(chain,nseg,index,slab,lane);
            #pragma unroll
            for (int n=0; n<16; ++n) dest[n*32] = make_float4(s[n][0],s[n][1],s[n][2],s[n][3]);
            edge += rev ? -span : span;
            index += rev ? -1 : 1;
        }
        __syncthreads();
        if constexpr (!rev) {
            const long long dst = (base+c*C+row)*W+h*D+8*col;
            *reinterpret_cast<uint4*>(o+dst) = *reinterpret_cast<uint4*>(f.v+off);
            if constexpr (replay) *reinterpret_cast<uint4*>(u+dst) = *reinterpret_cast<uint4*>(f.k+off);
        }
    }
}
// Transpose a register tile between the two mma operand orientations.
__device__ __forceinline__ unsigned transpose8(unsigned x) {
#if __CUDA_ARCH__ >= 750
    unsigned out;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(out) : "r"(x));
    return out;
#else
    return 0;  // mma.bf16 requires sm80
#endif
}

__device__ __forceinline__ void write_pair(bf16* dst, int W, int slab, int lane, const float c[2][4]) {
    #pragma unroll
    for (int j=0; j<2; ++j) {
        bf16* p = dst + (lane/4)*W + slab*16 + j*8 + (lane%4)*2;
        *reinterpret_cast<unsigned*>(p) = pack(c[j][0],c[j][1]);
        *reinterpret_cast<unsigned*>(p+8*W) = pack(c[j][2],c[j][3]);
    }
}

// One block per segment. Exchange buffer phases: (1) incoming tiles and
// partial hc sums, (2) input, u and -z tiles, (3) rounded adjoint. Each
// warp owns 16 values in the state recurrence, then 16 keys in dK and dQ.
struct alignas(16) ReplayFrame {
    Frame in;
    union {
        float pairs[4][16][2][32];
        // Put U after the 32 KiB exchange area. Read it again for dkt
        // so that a warp need not keep the whole U tile in registers.
        struct { bf16 NZ[M], gap[D*D-sizeof(Frame)/sizeof(bf16)-M], U[M]; } tmp;
    };
};
static_assert(sizeof(ReplayFrame) == 36864);
__global__ void __launch_bounds__(256) adjoint_k(const bf16* __restrict__ qb, const bf16* __restrict__ kb,
        const bf16* __restrict__ kt, const float* __restrict__ gamc, const float* __restrict__ beta,
        const bf16* __restrict__ u, const bf16* __restrict__ ckpt, const bf16* __restrict__ dout,
        const bf16* __restrict__ mats, bf16* __restrict__ dqb, bf16* __restrict__ dkb, bf16* __restrict__ dkt,
        bf16* __restrict__ dv, float* __restrict__ dbeta, float* __restrict__ hc,
        const float4* __restrict__ seeds, int T, int H, int span, const unsigned char* __restrict__ rs) {
    const int chain=blockIdx.x, part=blockIdx.y, h=chain%H, W=H*D, NC=T/C;
    const int tid=threadIdx.x, lane=tid%32, g=lane/4, t=lane%4, w=tid/32;
    const int row=tid/16, col=tid%16, off=offset(row,col);
    const int lo=part*span, hi=min(NC,lo+span);
    const long long base=(long long)(chain/H)*T;
    __shared__ ReplayFrame b;
    Frame &f=b.in;
    float s[16][4]={};
    if (hi<NC) {
        const float4* in = seeds + boundary(chain,gridDim.y,part,w,lane);
        #pragma unroll
        for (int n=0; n<16; ++n) {
            float4 v=in[32*n];
            s[n][0]=v.x; s[n][1]=v.y; s[n][2]=v.z; s[n][3]=v.w;
        }
    }
    for (int c=hi-1; c>=lo; --c) {
        const long long n0=base+c*C, start=n0*W+h*D, pos=start+row*W+8*col;
        const long long item=(long long)chain*NC+c;
        const unsigned *ck=reinterpret_cast<const unsigned*>(ckpt+item*D*D);
        cp16(f.q+off,qb+pos);
        cp16(f.k+off,kb+pos);
        cp16(f.t+off,kt+pos);
        cp16(f.v+off,dout+pos);
        if (tid<32) cp16(f.decay+tid*4,gamc+(n0/C)*W+h*D+tid*4);
        if (tid<64) cp16(f.mat+tid*8,mats+item*512+tid*8);
        cp_commit();
        const bool reset=rs && c+1<NC && rs[n0/C+1];
        // Reproduce the old two slabs per warp and the subsequent XOR sum.
        float hk[16][2] = {};
        #pragma unroll
        for (int n=0; n<16; ++n) {
            if (reset) {
                #pragma unroll
                for (int i=0; i<4; ++i) s[n][i]=0.f;
            }
            if (c+1<NC) {
                const unsigned *p=ck+D*D/2+(w*16+n)*64+lane;
                unsigned l=p[0], r=p[32];
                hk[n][0]=s[n][0]*__uint_as_float(l<<16)+s[n][2]*__uint_as_float(r<<16);
                hk[n][1]=s[n][1]*__uint_as_float(l&0xffff0000u)+s[n][3]*__uint_as_float(r&0xffff0000u);
            }
            if (!(w&1)) {
                b.pairs[w/2][n][0][lane]=hk[n][0];
                b.pairs[w/2][n][1][lane]=hk[n][1];
            }
        }
        cp_wait<0>();
        __syncthreads();
        if (w&1) {
            #pragma unroll
            for (int n=0; n<16; ++n) for (int j=0; j<2; ++j) {
                float x=b.pairs[w/2][n][j][lane]+hk[n][j];
                x+=__shfl_xor_sync(0xffffffffu,x,4);
                x+=__shfl_xor_sync(0xffffffffu,x,8);
                x+=__shfl_xor_sync(0xffffffffu,x,16);
                if (g==0) b.pairs[w/2][n][j][lane]=x;
            }
        }
        __syncthreads();
        if (tid<D) {
            float x=0.f;
            #pragma unroll
            for (int i=0; i<4; ++i) x+=b.pairs[i][tid/8][tid&1][(tid%8)/2];
            hc[(n0/C)*W+h*D+tid]=x;
        }
        __syncthreads();
        cp16(b.tmp.U+off,u+pos);
        cp_commit();
        unsigned da[8][4], va[4];
        tile<true,true>(va,f.v,w,lane);
        float r[2][4]={};
        #pragma unroll
        for (int x=0; x<8; ++x) {
            #pragma unroll
            for (int j=0; j<2; ++j) for (int i=0; i<4; ++i) {
                int n=2*x+j;
                s[n][i]*=f.decay[8*n+2*t+(i&1)];
            }
            as_left(da[x],s[2*x],s[2*x+1]);
            unsigned a[4];
            tile<false>(a,f.t,x,lane);
            mma(r[0],da[x],a[0],a[1]); mma(r[1],da[x],a[2],a[3]);
        }
        small(r,va,f.mat,g,t);
        unsigned a[4], z[4];
        as_left(a,r[0],r[1]);
        float inner[2][4]={};
        small(inner,a,f.mat+256,g,t);
        as_left(z,inner[0],inner[1]);
        #pragma unroll
        for (int i=0; i<4; ++i) z[i]^=0x80008000u;
        store_t(b.tmp.NZ,z,w,lane);
        #pragma unroll
        for (int x=0; x<8; ++x) {
            unsigned p[4],q[4];
            tile<true>(p,f.k,x,lane); tile<true>(q,f.q,x,lane);
            mma(s[2*x],z,p[0],p[1]); mma(s[2*x+1],z,p[2],p[3]);
            mma(s[2*x],va,q[0],q[1]); mma(s[2*x+1],va,q[2],q[3]);
        }
        cp_wait<0>();
        __syncthreads();
        uint4 dz=*reinterpret_cast<uint4*>(b.tmp.NZ+off);
        dz.x^=0x80008000u; dz.y^=0x80008000u; dz.z^=0x80008000u; dz.w^=0x80008000u;
        *reinterpret_cast<uint4*>(dv+pos)=dz;
        // Each warp computes DA. The same rounded entries serve as DA^T.
        float dr[2][2][4]={}, dw[2][2][4]={};
        #pragma unroll
        for (int x=0; x<8; ++x) {
            unsigned p[4],q[4],ub[4];
            tile<false>(p,b.tmp.NZ,x,lane); tile<false>(q,f.v,x,lane); tile<false>(ub,b.tmp.U,x,lane);
            unsigned nz[4]={p[0],p[2],p[1],p[3]}, dox[4]={q[0],q[2],q[1],q[3]};
            #pragma unroll
            for (int j=0; j<2; ++j) {
                mma(dr[0][j],nz,ub[2*j],ub[2*j+1]); mma(dr[1][j],dox,ub[2*j],ub[2*j+1]);
                if (c>0) {
                    const unsigned* src=ck+(x*16+2*w+j)*64+lane;
                    unsigned v0=transpose8(src[0]),v1=transpose8(src[32]);
                    mma(dw[0][j],nz,v0,v1); mma(dw[1][j],dox,v0,v1);
                }
            }
        }
        if (w==0 && t==(g>>1)) {
            #pragma unroll
            for (int j=0; j<2; ++j) {
                long long id=(n0+g+8*j)*H+h;
                float bt=beta[id];
                dbeta[id]=-dr[0][j][(g&1)+2*j]/fmaxf(bt*bt,1e-30f);
            }
        }
        unsigned tk[4], tq[4], tt[4], dat[2][4];
        tile<true>(tk,f.k,w,lane); tile<true>(tq,f.q,w,lane); tile<true>(tt,f.t,w,lane);
        #pragma unroll
        for (int m=0; m<2; ++m) {
            #pragma unroll
            for (int j=0; j<2; ++j) for (int i=0; i<4; ++i)
                if (8*j+2*t+(i&1)>=g+8*(i/2)+m) dr[m][j][i]=0.f;
            unsigned ad[4];
            as_left(ad,dr[m][0],dr[m][1]);
            dat[m][0]=transpose8(ad[0]); dat[m][1]=transpose8(ad[2]);
            dat[m][2]=transpose8(ad[1]); dat[m][3]=transpose8(ad[3]);
            mma(dw[m][0],ad,tt[0],tt[1]); mma(dw[m][1],ad,tt[2],tt[3]);
            write_pair((m ? dqb : dkb)+start,W,w,lane,dw[m]);
        }
        __syncthreads();
        unsigned *sb=reinterpret_cast<unsigned*>(&b);
        #pragma unroll
        for (int x=0; x<8; ++x) for (int i=0; i<4; ++i)
            sb[((w*8+x)*4+i)*32+lane]=da[x][i];
        __syncthreads();
        float dx[2][4]={};
        #pragma unroll
        for (int x=0; x<8; ++x) {
            unsigned ub[4];
            tile<false>(ub,b.tmp.U,x,lane);
            unsigned us[4]={ub[0],ub[2],ub[1],ub[3]};
            #pragma unroll
            for (int j=0; j<2; ++j) {
                unsigned *p=sb+((x*8+w)*4+2*j)*32+lane;
                unsigned v0=transpose8(p[0]),v1=transpose8(p[32]);
                mma(dx[j],us,v0,v1);
            }
        }
        mma(dx[0],dat[0],tk[0],tk[1]); mma(dx[1],dat[0],tk[2],tk[3]);
        mma(dx[0],dat[1],tq[0],tq[1]); mma(dx[1],dat[1],tq[2],tq[3]);
        write_pair(dkt+start,W,w,lane,dx);
        __syncthreads();
    }
}
} // namespace seg
