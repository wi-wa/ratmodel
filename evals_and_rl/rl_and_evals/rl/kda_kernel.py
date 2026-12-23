"""Builds rl/kda_step.cu with nvcc (once per source hash and GPU architecture) and calls it through ctypes."""
import ctypes, hashlib, os, subprocess
import torch

_lib = None


def lib():
    global _lib
    if _lib is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kda_step.cu")
        digest = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
        cache = os.path.join(os.environ.get("XDG_CACHE_HOME", "/tmp"), "rl_kda")
        os.makedirs(cache, exist_ok=True)
        arch = "sm_%d%d" % torch.cuda.get_device_capability()
        so = os.path.join(cache, f"libkdastep_{digest}_{arch}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            r = subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", src, "-o", tmp],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
            os.replace(tmp, so)
        torch.cuda.init()
        _lib = ctypes.CDLL(so)
        _lib.kda_step.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
    return _lib


def kda_step(S, q, k, v, eg, beta):
    """S [B, H, 128, 128] fp32 (updated in place); q, k, v, eg [B, H, 128], beta [B, H], fp32. Returns o [B, H, 128]."""
    B, H, D = q.shape
    assert D == 128 and S.is_contiguous() and S.dtype == torch.float32
    q, k, v, eg, beta = (t.contiguous() for t in (q, k, v, eg, beta))
    bkq = (beta * (k * q).sum(-1)).contiguous()
    o = torch.empty_like(q)
    rc = lib().kda_step(S.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), eg.data_ptr(), beta.data_ptr(),
                        bkq.data_ptr(), o.data_ptr(), B * H, torch.cuda.current_stream().cuda_stream)
    if rc != 0:
        raise RuntimeError(f"kda_step failed with CUDA error {rc}")
    return o
