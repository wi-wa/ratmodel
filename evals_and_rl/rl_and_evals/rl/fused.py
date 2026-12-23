"""Builds rl/fused.cu with nvcc (once per source hash and GPU architecture); its kernels and cuBLAS's batched product
with pointer arrays (bf16 in and out, fp32 sums) through ctypes. Everything is launched on PyTorch's current stream,
so a CUDA graph records it."""
import ctypes, glob, hashlib, os, subprocess
import torch

V, I, Fl, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong
_lib = _cb = _h = None
_one, _zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
SIG = dict(f_emb=[V, V, V, V, Fl, I, I, V], f_mix=[V, V, I, V, V, Fl, V, V, I, I, V], f_acc=[V, V, I, V, V, Fl, I, I, V],
           f_kda=[V] * 12 + [I, I, I, I, Fl, Fl, V], f_attn=[V] * 8 + [I, I, I, I, I, I, Fl, V], f_route=[V, V, V, V, I, I, I, I, V],
           f_plan=[V, I, I, I, I, V, V, V, U, U, U, U, V, V, V], f_gather=[V, V, V, V, V, I, I, I, V], f_swiglu=[V, V, V, I, I, V],
           f_moeout=[V, V, V, I, I, I, I, I, V], f_uptile=[V, V, V, V, I, I, I, I, I, V],
           f_dntile=[V, V, V, V, I, I, I, I, I, I, V], f_sample=[V, Fl, U, V, V, V, V, I, I, V])


def lib():
    global _lib, _cb, _h
    if _lib is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fused.cu")
        digest = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
        cache = os.path.join(os.environ.get("XDG_CACHE_HOME", "/tmp"), "rl_fused")
        os.makedirs(cache, exist_ok=True)
        arch = "sm_%d%d" % torch.cuda.get_device_capability()
        so = os.path.join(cache, f"libfused_{digest}_{arch}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            r = subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", src, "-o", tmp],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
            os.replace(tmp, so)
        torch.cuda.init()
        _lib = ctypes.CDLL(so)
        for name, sig in SIG.items():
            getattr(_lib, name).argtypes = sig
        import nvidia.cublas
        _cb = ctypes.CDLL(glob.glob(os.path.join(nvidia.cublas.__path__[0], "lib", "libcublas.so.*"))[0])
        _h = ctypes.c_void_p()
        assert _cb.cublasCreate_v2(ctypes.byref(_h)) == 0
        _cb.cublasSetStream_v2.argtypes = [V, V]
        _cb.cublasGemmBatchedEx.argtypes = [V, I, I, I, I, I, V, V, I, I, V, I, I, V, V, I, I, I, I, I]
    return _lib


def stream():
    return torch.cuda.current_stream().cuda_stream


def call(name, *args):
    rc = getattr(lib(), name)(*args, stream())
    if rc != 0:
        raise RuntimeError(f"{name}: CUDA error {rc}")


def gemm_batched(m, n, k, A, lda, B, ldb, C, ldc, count, ta=0, tb=0):
    """count column-major products C[i] (m x n) = A[i] (m x k) B[i] (k x n); A, B, C: device arrays of pointers (int64),
    the matrices bf16, sums in fp32."""
    lib()
    _cb.cublasSetStream_v2(_h, stream())
    rc = _cb.cublasGemmBatchedEx(_h, ta, tb, m, n, k, ctypes.byref(_one), A.data_ptr(), 14, lda, B.data_ptr(), 14, ldb,
                                 ctypes.byref(_zero), C.data_ptr(), 14, ldc, count, 68, -1)
    if rc != 0:
        raise RuntimeError(f"cublasGemmBatchedEx: status {rc}")
