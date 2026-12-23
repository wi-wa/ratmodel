"""CUDA entry points exclusive to 1280-wide Hopper pretraining.

Like cuda_ext, this builds shared libraries lazily. Compile on just one local
rank per kernel family and pass the actual calling stream to every launch.
"""

import ctypes
import fcntl
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(None)
def library(name):
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("fast20 requires Hopper (SM90)")
    root = Path(__file__).resolve().parent
    source = root / (name + ".cu")
    digest = hashlib.sha256(source.read_bytes())
    for header in sorted(root.glob("*.cuh")):
        digest.update(header.read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "moek"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"fast20_{name}_{digest.hexdigest()[:16]}_sm90a.so"
    if not target.exists():
        with open(target.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                tmp = target.with_suffix(f".{os.getpid()}.tmp")
                subprocess.run(
                    [
                        "nvcc",
                        "-O3",
                        "-std=c++17",
                        "-gencode=arch=compute_90a,code=sm_90a",
                        "-shared",
                        "-Xcompiler",
                        "-fPIC",
                        str(source),
                        "-o",
                        str(tmp),
                    ],
                    check=True,
                )
                tmp.replace(target)
    # Tensor-map descriptors are supplied by the installed NVIDIA driver.
    ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
    return ctypes.CDLL(str(target))


def call(module, entry, *args):
    params = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if not arg.is_cuda or not arg.is_contiguous():
                raise ValueError(f"{module}.{entry} needs contiguous CUDA tensors")
            params.append(ctypes.c_void_p(arg.data_ptr()))
        elif isinstance(arg, float):
            params.append(ctypes.c_float(arg))
        else:
            params.append(arg)
    params.append(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    code = getattr(library(module), entry)(*params)
    if code:
        raise RuntimeError(f"fast20 {module}.{entry} failed with CUDA status {code}")
