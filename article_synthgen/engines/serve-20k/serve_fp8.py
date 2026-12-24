"""Serve Qwen's pinned FP8 release using Marlin or Humming on Ampere."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_probe as ep

parser = argparse.ArgumentParser()
devices = parser.add_mutually_exclusive_group(required=True)
devices.add_argument("--gpu", type=int)
devices.add_argument("--ep-gpus", type=int, nargs="+")
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--context-length", type=int, default=32768)
parser.add_argument("--streams", type=int, default=512)
parser.add_argument("--mtp", type=int, default=0)
parser.add_argument("--profile-dir", type=Path)
parser.add_argument("--capture-widths", nargs="*", type=int, default=[])
parser.add_argument("--prefill-tokens", type=int, default=8192)
parser.add_argument("--stream-interval", type=int, default=1)
parser.add_argument("--memory-fraction", type=float, default=0.96)
parser.add_argument("--recurrent-state", choices=("float32", "bfloat16"))
parser.add_argument("--host-ple", action="store_true")
parser.add_argument("--bf16-kv", action="store_true")
parser.add_argument("--moe-backend", choices=("marlin", "humming"), default="marlin")
parser.add_argument("--dry-run", action="store_true", help="Print argv without accessing GPUs or starting a server")
args = parser.parse_args()
args.gpus = args.ep_gpus or [args.gpu]
if len(set(args.gpus)) != len(args.gpus):
    parser.error("Expert-parallel ranks must use distinct devices")
args.server_max = args.streams
cmd = ep.command(args, args.port)
cmd[cmd.index("--max-model-len") + 1] = str(args.context_length)
cmd[cmd.index("--gpu-memory-utilization") + 1] = str(args.memory_fraction)
cmd[cmd.index("--kv-cache-dtype") + 1] = "auto" if args.bf16_kv else "fp8_e4m3"
start = cmd.index("--cudagraph-capture-sizes")
stop = cmd.index("--disable-log-requests")
sizes = [n for n in (1,4,16,32,64,96,128,192,256,384,512,640,768,1024) if n <= args.streams]
if any(n < 1 or n > args.streams for n in args.capture_widths):
    parser.error("Capture widths must be positive and within the worker stream limit")
sizes = sorted(set(sizes + args.capture_widths + [args.streams]))
cmd[cmd.index("--max-num-batched-tokens") + 1] = str(args.prefill_tokens)
compile_config = {"prefill_cudagraph_capture_token_sizes":[1,8,32,64,128,256], "decode_cudagraph_capture_request_sizes":sizes}
cmd[start:stop] = ["--compilation-config", json.dumps(compile_config)]
cmd.extend(["--moe-backend", args.moe_backend, "--engram-config", json.dumps({"cpu_offload":args.host_ple})])
if args.ep_gpus:
    cmd[cmd.index("--tensor-parallel-size") + 1] = "1"
    cmd.extend(["--data-parallel-size", str(len(args.gpus)), "--enable-expert-parallel",
                "--all2all-backend", "allgather_reducescatter",
                "--data-parallel-address", "127.0.0.1",
                "--data-parallel-rpc-port", str(args.port + 10000)])
cmd.extend(["--stream-interval",str(args.stream_interval),"--performance-mode","throughput"])
if args.recurrent_state:
    cmd.extend(["--mamba-ssm-cache-dtype",args.recurrent_state])
if args.profile_dir:
    if not args.dry_run:
        args.profile_dir.mkdir(parents=True,exist_ok=True)
    cmd.extend(["--profiler-config",json.dumps({"profiler":"torch","torch_profiler_dir":str(args.profile_dir.resolve()),"torch_profiler_activities":["CUDA"],"max_iterations":6})])
if args.mtp:
    cmd.extend(["--speculative-config", json.dumps({"method":"mtp","num_speculative_tokens":args.mtp,"index_share_for_mtp_iteration":True})])
if args.dry_run:
    print(json.dumps({"gpus": args.gpus, "command": cmd}))
    sys.exit(0)
if not set(args.gpus) <= ep.bench.GPU_UUID.keys():
    parser.error("All requested devices must be assigned in RATMODEL_GPU_UUIDS")
ep.verify()
env = ep.environment(args)
ep.bench.nv.nvmlInit()
try:
    for gpu in args.gpus:
        ep.bench.free_gpu(gpu)
finally:
    ep.bench.nv.nvmlShutdown()
print(json.dumps({"gpus":args.gpus,"command":cmd}), flush=True)
os.execve(cmd[0], cmd, env)
