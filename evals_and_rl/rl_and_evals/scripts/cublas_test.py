"""Is cublasGemmBatchedEx (pointer arrays, bf16 in, fp32 compute) fast, and can a CUDA graph record it?"""
import ctypes, glob, os, time, torch
import nvidia.cublas
so = glob.glob(os.path.join(os.path.dirname(nvidia.cublas.__path__[0] + "/"), "lib", "libcublas.so.*"))[0]
cb = ctypes.CDLL(so)
h = ctypes.c_void_p()
assert cb.cublasCreate_v2(ctypes.byref(h)) == 0
V = ctypes.c_void_p
cb.cublasGemmBatchedEx.argtypes = [V, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, V, V, ctypes.c_int,
                                   ctypes.c_int, V, ctypes.c_int, ctypes.c_int, V, V, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
cb.cublasSetStream_v2.argtypes = [V, V]
BF, C32 = 14, 68
one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
E, d, h2 = 256, 1024, 512
W = (torch.randn(E, d, h2, device="cuda") * 0.02).to(torch.bfloat16)          # row-major [d, 2h] per expert


def run(T, R, algo, graph=False, reps=20):
    X = torch.randn(T, R, d, device="cuda").to(torch.bfloat16)
    H = torch.zeros(T, R, h2, device="cuda", dtype=torch.bfloat16)
    e = torch.randint(0, E, (T,), device="cuda")
    A = (W.data_ptr() + e * (d * h2 * 2)).contiguous()                          # int64 device arrays of pointers
    B = (X.data_ptr() + torch.arange(T, device="cuda") * (R * d * 2)).contiguous()
    C = (H.data_ptr() + torch.arange(T, device="cuda") * (R * h2 * 2)).contiguous()

    def call():
        cb.cublasSetStream_v2(h, torch.cuda.current_stream().cuda_stream)
        rc = cb.cublasGemmBatchedEx(h, 0, 0, h2, R, d, ctypes.byref(one), A.data_ptr(), BF, h2, B.data_ptr(), BF, d,
                                    ctypes.byref(zero), C.data_ptr(), BF, h2, T, C32, algo)
        assert rc == 0, rc
    call(); torch.cuda.synchronize()
    ref = torch.bmm(X, W[e])
    err = (H.float() - ref.float()).abs().max().item()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            call()
        f = g.replay
    else:
        f = call
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        f()
    torch.cuda.synchronize(); t1 = (time.perf_counter() - t0) / reps
    We = W[e].contiguous()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        torch.bmm(X, We)
    torch.cuda.synchronize(); t2 = (time.perf_counter() - t0) / reps
    print(f"T {T} R {R} algo {algo} graph {graph}: batched-ptr {1e3 * t1:.3f} ms, torch.bmm on gathered weights {1e3 * t2:.3f} ms, "
          f"max diff {err:.4f}", flush=True)


for T, R in ((256, 1), (320, 4), (384, 16), (512, 32), (64, 128)):
    for algo in (-1, 99):
        try:
            run(T, R, algo)
        except AssertionError as ex:
            print(f"T {T} R {R} algo {algo}: cuBLAS status {ex}", flush=True)
try:
    run(384, 16, -1, graph=True)
except Exception as ex:
    print("graph:", str(ex)[:200])
