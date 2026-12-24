"""One supervised Qwen replica per selected GPU for the 36-visit run."""
import asyncio
import fcntl
import os
import signal
import socket
import sys
import time

import aiohttp

import qwen_cap_run as cap
from v2_36_inputs import RUN, ROOT, MODEL, LOCAL, save, check

GPUS = (2, 3, 4, 5, 6, 7)
PORTS = {gpu: 19440 + gpu for gpu in GPUS}
URLS = {g: f'http://127.0.0.1:{p}/v1' for g,p in PORTS.items()}


def receipt_path(gpu):
    # Keep GPU 7's existing supervisor and its receipt during expansion.
    return RUN/('server.json' if gpu == 7 else f'server-{gpu}.json')


async def serve(gpu):
    port = PORTS[gpu]
    url = URLS[gpu]
    lock = receipt_path(gpu).with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUN/'finished.json').exists():
        return
    check(gpu in cap.GPU_UUID, 'GPU is missing from RATMODEL_GPU_UUIDS')
    used,pids = cap.inventory()[gpu]
    check(used<=128 and not pids, f'GPU {gpu} in use. No server started.')
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1',port))
    halt = asyncio.Event()
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(sig, halt.set)
    with (RUN/f'gpu-{gpu}.log').open('ab') as f:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, __file__, 'worker', str(os.getpid()), str(gpu), cwd=ROOT,
            stdout=f, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    def receipt(state):
        save(receipt_path(gpu), dict(state=state, gpu=gpu, uuid=cap.GPU_UUID[gpu], url=url,
            pid=os.getpid(),worker=proc.pid,time=time.time(),revision=MODEL['model_revision']))
    try:
        receipt('starting')
        async with aiohttp.ClientSession() as session:
            # cap.ready checks both the served revision and process owning the socket.
            ok = await asyncio.wait_for(cap.ready(session,port-19240,proc,LOCAL,MODEL),600)
            check(ok, 'GPU was claimed during startup')
        print('Ready',gpu,proc.pid,url,flush=True)
        while not halt.is_set() and not (RUN/'finished.json').exists():
            check(proc.returncode is None, f'Worker exited with {proc.returncode}')
            receipt('ready')
            try:
                await asyncio.wait_for(halt.wait(),10)
            except TimeoutError:
                pass
    finally:
        receipt('stopping')
        await cap.stop_worker(proc)
        receipt('stopped')


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) == 4 and sys.argv[1] == 'worker':
        gpu = int(sys.argv[3])
        check(gpu in GPUS and gpu in cap.GPU_UUID, 'GPU outside article allocation')
        cap.link_to_parent(int(sys.argv[2]))
        cap.worker(gpu, LOCAL, port=PORTS[gpu])
    else:
        gpu = int(sys.argv[1]) if len(sys.argv) == 2 else 7
        check(gpu in GPUS and len(sys.argv) <= 2, 'Invalid GPU selection')
        asyncio.run(serve(gpu))
