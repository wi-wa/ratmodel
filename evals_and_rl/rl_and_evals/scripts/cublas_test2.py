"""Where the small-batch time of the expert products goes: weights read (random experts) or per-tile work (one expert)?"""
import ctypes, time, torch
from rl import fused as F_
F_.lib()
cb, h = F_._cb, F_._h
E, d, h2, hh = 256, 1024, 512, 256
Wu = (torch.randn(E, d, h2, device="cuda") * 0.02).to(torch.bfloat16)       # row-major [d, 2h]
Wd = (torch.randn(E, hh, d, device="cuda") * 0.02).to(torch.bfloat16)       # row-major [h, d]
one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)


def t(f, reps=50):
    f(); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        f()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / reps


def gemm(ta, tb, m, n, k, A, lda, B, ldb, C, ldc, T):
    cb.cublasSetStream_v2(h, F_.stream())
    rc = cb.cublasGemmBatchedEx(h, ta, tb, m, n, k, ctypes.byref(one), A.data_ptr(), 14, lda, B.data_ptr(), 14, ldb,
                                ctypes.byref(zero), C.data_ptr(), 14, ldc, T, 68, -1)
    assert rc == 0, rc


for T, R in ((60, 4), (160, 4), (208, 8), (260, 16), (512, 32)):
    ar = torch.arange(T, device="cuda")
    X = torch.randn(T * R, d, device="cuda").to(torch.bfloat16); H = torch.zeros(T * R, h2, device="cuda", dtype=torch.bfloat16)
    A = torch.randn(T * R, hh, device="cuda").to(torch.bfloat16); Y = torch.zeros(T * R, d, device="cuda", dtype=torch.bfloat16)
    Y2 = torch.zeros(T * d * R, device="cuda", dtype=torch.bfloat16)
    pX, pH = X.data_ptr() + ar * (R * d * 2), H.data_ptr() + ar * (R * h2 * 2)
    pA, pY, pY2 = A.data_ptr() + ar * (R * hh * 2), Y.data_ptr() + ar * (R * d * 2), Y2.data_ptr() + ar * (R * d * 2)
    for name, e in (("random experts", torch.randint(0, E, (T,), device="cuda")), ("one expert", torch.zeros(T, dtype=torch.long, device="cuda"))):
        pu, pd = Wu.data_ptr() + e * (d * h2 * 2), Wd.data_ptr() + e * (hh * d * 2)
        up = t(lambda: gemm(0, 0, h2, R, d, pu, h2, pX, d, pH, h2, T))
        up2 = t(lambda: gemm(1, 1, R, h2, d, pX, d, pu, h2, pH, R, T))            # [R x 2h] column-major
        dn = t(lambda: gemm(0, 0, d, R, hh, pd, d, pA, hh, pY, d, T))
        dn2 = t(lambda: gemm(1, 1, R, d, hh, pA, hh, pd, d, pY2, R, T))          # C^T = A^T W: [R x d] column-major
        ref = torch.bmm(A.view(T, R, hh), Wd[e])
        e1 = (Y.view(T, R, d).float() - ref.float()).abs().max().item()
        e2 = (Y2.view(T, d, R).transpose(1, 2).float() - ref.float()).abs().max().item()
        print(f"T {T} R {R} {name}: up {up:.3f} ms, up transposed {up2:.3f} ms, down {dn:.3f} ms, down transposed {dn2:.3f} ms (diffs {e1:.3f} {e2:.3f})", flush=True)
