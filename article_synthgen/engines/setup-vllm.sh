#!/usr/bin/env bash
# Exact CPython 3.12 snapshot of the measured Linux vLLM environment.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
runtime="${1:?Pass a new venv path}"
if [[ -e "$runtime" ]]; then
    echo "Choose a new venv path" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES='' UV_HTTP_TIMEOUT=240
uv venv --python 3.12.11 "$runtime"
# This is a full environment snapshot. Do not re-resolve transitive versions.
uv pip install --python "$runtime/bin/python" --no-deps -r "$here/requirements.lock"
"$runtime/bin/python" -c 'import torch, vllm, humming; print(vllm.__version__, torch.__version__, torch.version.cuda)'
