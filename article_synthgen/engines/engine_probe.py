"""Production vLLM command and environment from the Qwen4 serving probes."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import bench

PINS = bench.PINS
MODEL = bench.MODELS / PINS["tokenizer"] / PINS["tokenizer_revision"]
SNAPSHOT = bench.MODELS / PINS["model"] / PINS["revision"]
ENV = Path(sys.prefix)


def verify():
    for name in ("vllm", "torch", "humming-kernels"):
        if version(name) != PINS[name.replace("-", "_")]:
            raise RuntimeError(f"Package pin changed for {name}")
    for name, checksum in PINS["tokenizer_compat_sha256"].items():
        path = MODEL / "tokenizer-compat" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f"Changed tokenizer file {name}")
    index = (SNAPSHOT / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != PINS["model_index_sha256"]:
        raise RuntimeError("Changed model index")
    for name in set(json.loads(index)["weight_map"].values()):
        if not (SNAPSHOT / name).is_file():
            raise RuntimeError(f"Missing model file {name}")
    if not (ENV / "bin/vllm").is_file():
        raise RuntimeError("Use the pinned generator environment")


def command(args, port):
    tok = MODEL / "tokenizer-compat"
    return [str(ENV / "bin/vllm"), "serve", str(SNAPSHOT), "--tensor-parallel-size", str(len(args.gpus)),
            "--served-model-name", "qwen4-local", "--host", "127.0.0.1", "--port", str(port),
            "--tokenizer", str(tok), "--tokenizer-mode", "hf", "--chat-template", str(tok / "chat_template.jinja"),
            "--reasoning-parser", "qwen4", "--dtype", "bfloat16", "--kv-cache-dtype", "auto",
            "--attention-config", '{"indexer_kv_dtype":"bf16"}', "--language-model-only",
            "--max-model-len", "57344", "--enable-prefix-caching", "--max-num-seqs", str(args.server_max),
            "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.96",
            "--cudagraph-capture-sizes", "1", "2", "4", "8", "16", "32", "64", "--disable-log-requests"]


def environment(args):
    env = os.environ.copy()
    cuda = Path(env.get("CUDA_HOME", "/usr/local/cuda-13.0"))
    cc, cxx = env.get("CC", "gcc-13"), env.get("CXX", "g++-13")
    cache = Path(env.get("RATMODEL_ENGINE_CACHE", ENV / "engine-cache"))
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=",".join(bench.GPU_UUID[i] for i in args.gpus),
               CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), PATH=f"{ENV}/bin:{cuda}/bin:" + env["PATH"],
               CC=cc, CXX=cxx, CUDAHOSTCXX=cxx, NVCC_CCBIN=cxx, OMP_NUM_THREADS="6",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               VLLM_NO_USAGE_STATS="1", VLLM_USE_RUST_FRONTEND="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               LD_LIBRARY_PATH=f"{cuda}/lib64:" + env.get("LD_LIBRARY_PATH", ""),
               TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
               XDG_CACHE_HOME=str(cache), VLLM_CACHE_ROOT=str(cache / "vllm"),
               VLLM_CONFIG_ROOT=str(cache / "config"), CUDA_CACHE_PATH=str(cache / "cuda"),
               TVM_FFI_CACHE_DIR=str(cache / "tvm"))
    return env


if __name__ == "__main__":
    verify()
    print("Package, tokenizer, chat template, model index and shard presence checks passed.")
