"""Bitwise comparisons (including states and restart boundaries) and paired CUDA event timings."""
import sys, statistics
import torch
from src import cuda_ext as C

torch.manual_seed(143)
torch.set_default_device('cuda')
bf = torch.bfloat16
C.lib()


def same(key, a, b):
    if torch.equal(a,b) and torch.isfinite(a).all():
        return
    diff = torch.nonzero(a != b)
    print(key, 'mismatches', len(diff), 'of', a.numel(), 'rel',
          float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-30)))
    if len(diff):
        ind = tuple(diff[0].tolist())
        print('first', ind, float(a[ind]), float(b[ind]))
    raise AssertionError(key)


def case(B,T,H,spans,docs=False,hard=False):
    D = 128
    N = B*T
    print(f'{B} x {T} x {H} docs={docs} hard={hard}')
    mat = lambda: torch.randn(N,H*D,dtype=bf)
    q,k,v,do = mat(),mat(),mat(),mat()
    g = -torch.rand(N,H*D) * 0.012
    if hard:
        g[:,::16] = -5.
        g[:,1::16] = -1.e-8
    c = g.view(N//16,16,-1).cumsum(1)
    gamc = c[:,15].exp().contiguous()
    e = c.view_as(g).exp()
    qb, kb, kt = [(p * (m / D**0.5)).to(bf) for p,m in ((q,e),(k,e),(k,e.reciprocal()))]
    beta = torch.rand(N,H)
    if hard:
        beta[::7] = 0.
    rs = None
    if docs:
        rs = torch.zeros(N//16,dtype=torch.uint8)
        rs[::T//16] = 1
        for j in (1,2,3,4,7,9,13,27,511,1024,1249,2047):
            if j < len(rs):
                rs[j] = 1
    args = (qb,kb,kt,v,gamc,beta,T)
    def orig():
        return C.kda_fwd(*args,D,rs)
    o0,u0,ck0 = orig()
    def back(span):
        return C.kda_bwd(qb,kb,kt,gamc,beta,u0,ck0,do,T,D,rs,span)
    b0 = back(0)
    for span in spans:
        o,_,seeds = C.kda_segment_fwd(*args,span,rs)
        same('first o',o,o0)
        o,u,ck = C.kda_segment_fwd(*args,span,rs,seeds)
        same('replay o',o,o0)
        same('u',u,u0)
        same('ck',ck[:,1:],ck0[:,1:])
        for name,a,b in zip(('dqb','dkb','dkt','dv','dbeta','hc'),back(span),b0):
            same(name,a,b)
        print('span',span,'exact')
    if T < 8192:
        return
    for span in [0]+spans:
        times = []
        for rep in range(12):
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            ev[0].record()
            if span:
                seeds = C.kda_segment_fwd(*args,span,rs)[2]
            else:
                orig()
            ev[1].record()
            if span:
                C.kda_segment_fwd(*args,span,rs,seeds)
            else:
                orig()
            ev[2].record()
            back(span)
            ev[3].record()
            ev[3].synchronize()
            if rep >= 3:
                times.append([a.elapsed_time(b) for a,b in zip(ev,ev[1:])])
        med = [statistics.median(x) for x in zip(*times)]
        print(f'{B}x{T} span={span} parts={1+(T//16-1)//span if span else 0} '
              f'first/replay/bwd ms {med[0]:.3f} {med[1]:.3f} {med[2]:.3f} total {sum(med):.3f}')


case(2,48,3,[1,2,3])
case(2,224,5,[1,2,4,6,9],True,True)
case(1,1024,10,[7,16],False,True)
if 'small' not in sys.argv:
    case(4,8192,10,[512,256,171,128])
    case(6,8192,10,[512,256,171])
    case(8,8192,10,[512,256])
    case(1,32768,10,[512,256,171,128],True)
    case(2,32768,10,[512,342,256],True)
print('ok')
