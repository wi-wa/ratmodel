"""Shared identity and occupancy checks for the measured single-GPU engines."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pynvml as nv

PINS = json.loads(Path(__file__).with_name("pins.json").read_bytes())
REV = PINS["tokenizer_revision"]
MODELS = Path(os.environ.get("RATMODEL_MODEL_ROOT", Path(sys.prefix).parent / "models")).resolve()


def allocation():
    """Accept only explicit physical index -> UUID assignments, including for child processes."""
    raw = json.loads(os.environ.get("RATMODEL_GPU_UUIDS", "{}"))
    parsed = {int(k): v for k, v in raw.items()}
    if len(parsed) != len(raw) or len(set(parsed.values())) != len(parsed):
        raise ValueError("Repeated device mapping")
    for i, uuid in parsed.items():
        if i < 0 or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
            raise ValueError("Invalid GPU allocation")
    return parsed


GPU_UUID = allocation()


def free_gpu(i):
    if i not in GPU_UUID:
        raise RuntimeError(f"GPU {i} is missing from RATMODEL_GPU_UUIDS")
    physical = subprocess.check_output(
        ["nvidia-smi", "-i", str(i), "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True).strip().split(", ")
    if physical[0] != GPU_UUID[i]:
        raise RuntimeError(f"GPU {i} has changed identity")
    h = nv.nvmlDeviceGetHandleByUUID(GPU_UUID[i])
    compute = nv.nvmlDeviceGetComputeRunningProcesses(h)
    try:
        graphics = nv.nvmlDeviceGetGraphicsRunningProcesses(h)
    except nv.NVMLError_NotSupported:
        graphics = []
    if compute or graphics or int(physical[1]) > 128:
        raise RuntimeError(f"GPU {i} occupied, {physical[1]} MiB")
    return h


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Print a mapping for previously allocated device indices.")
    parser.add_argument("indices", nargs="+", type=int)
    indices = parser.parse_args().indices
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                      "--format=csv,noheader,nounits"], text=True)
    devices = {int(k): v.strip() for k, v in (line.split(",") for line in result.splitlines())}
    if len(indices) != len(set(indices)) or not set(indices) <= devices.keys():
        parser.error("Invalid GPU indices")
    print(json.dumps({i: devices[i] for i in indices}))
