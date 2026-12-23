"""Serve the pilot or the four-replica continuation, keeping MWDF's GPUs free."""
import asyncio
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

import aiohttp

import qwen_cap_run as cap
from qwen_articles import check_endpoint
from v2_prior import RUN, ROOT

cap.GPU_UUID.update({0:'GPU-67a6652b-4444-fac9-c6c7-bc58778fad24',
                     7:'GPU-2a15838d-3eec-9fcb-b1bb-eeb24fb298b6'})
CANDIDATES = (4,0,5,2,6,7)
CFG = json.loads((ROOT/'configs/config.json').read_bytes())
PORT = 19340
CONTINUE = sys.argv[1:] == ['--continue-run']
LIMIT = 4 if CONTINUE else 3
if CONTINUE:
    CANDIDATES = (4,5,2,6)  # Keep the independent writer on GPU 7.
    RUN = RUN.parent/'qwen4-2x-continue'
    RUN.mkdir(mode=0o700,exist_ok=True)
FINISHED = RUN/('run.finished' if CONTINUE else 'pilot.finished')


def write_status(workers, ready):
    tmp = RUN/'fleet.tmp'
    tmp.write_text(json.dumps(dict(pid=os.getpid(), timestamp=time.time(), limit=LIMIT,
        workers={g:p.pid for g,p in workers.items()},
        endpoints={g:f'http://127.0.0.1:{PORT+g}/v1' for g in ready}),indent=2))
    tmp.replace(RUN/'fleet.json')


async def fleet():
    lock=(RUN/'fleet.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    halt=asyncio.Event()
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig,halt.set)
    workers,ready,retry={},{},{}
    try:
        async with aiohttp.ClientSession() as session:
            while not halt.is_set() and not FINISHED.exists():
                for g,p in list(workers.items()):
                    if p.returncode is not None:
                        print(time.time(),'exit',g,p.returncode,flush=True)
                        ready.pop(g,None)
                        del workers[g]
                        retry[g]=time.time()+120
                if len(workers)<LIMIT:
                    inventory=cap.inventory()
                    for g in CANDIDATES:
                        used,pids=inventory[g]
                        if g in workers or used>128 or pids or retry.get(g,0)>time.time():continue
                        with (RUN/f'gpu-{g}.log').open('ab') as log:
                            proc=await asyncio.create_subprocess_exec(
                                sys.executable,__file__,str(g),str(os.getpid()),cwd=ROOT,
                                start_new_session=True,stdout=log,stderr=asyncio.subprocess.STDOUT)
                        workers[g]=proc
                        print(time.time(),'start',g,proc.pid,flush=True)
                        if len(workers)==LIMIT:break
                for g,p in workers.items():
                    if g not in ready:
                        try:
                            if await cap.ready(session,g+100,p,CFG['local_articles'],CFG['run']):
                                ready[g]=p.pid
                                print(time.time(),'ready',g,p.pid,flush=True)
                                write_status(workers,ready)
                        except RuntimeError as exc:
                            print(exc,flush=True)
                            await cap.stop_worker(p)
                write_status(workers,ready)
                try:await asyncio.wait_for(halt.wait(),15)
                except TimeoutError:pass
    finally:
        write_status({}, {})
        await asyncio.gather(*(cap.stop_worker(p) for p in workers.values()))


if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)==3:
        gpu=int(sys.argv[1])
        if gpu not in CANDIDATES:raise ValueError(gpu)
        cap.link_to_parent(int(sys.argv[2]))
        cap.worker(gpu,CFG['local_articles'],port=PORT+gpu)
    else:
        asyncio.run(fleet())
