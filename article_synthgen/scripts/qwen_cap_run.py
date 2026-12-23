"""Run one Birget article job after tagall releases its GPUs. All services belong to this job."""
import argparse
import asyncio
from contextlib import ExitStack
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
import time

import aiohttp
from aiohttp import web

from generate_corpus import ROOT, save
from qwen_articles import check_endpoint, select_replicas

NAME = 'qwen4-articles-exhaust'
DEPENDENCY = 'projects/kimi_traces/claude/tagall'
FOLDER = ROOT / 'outputs' / NAME
ENGINE = ROOT / 'outputs/model-test-2026-12-local/engines'
GPU_UUID = {
    1: 'GPU-47849093-36f3-2837-b59c-4418a6465bf6',
    2: 'GPU-9e378485-4f5a-2bba-21f1-df5fb18f17ff',
    3: 'GPU-2e5afd7d-05b9-efc9-a284-e0afa62c70e5',
    4: 'GPU-4561992f-3f07-1cfe-9625-8de0e4480791',
    5: 'GPU-a021c77c-3f85-4f7d-13e3-47d7c4a130d3',
    6: 'GPU-f477ffe0-cf9e-ea5e-4906-d06a7225ad31',
}
BUSY = 75


def active_panes():
    text = subprocess.check_output(
        ['tmux', '-L', 'agents', 'list-panes', '-a', '-F', '#{session_name} #{pane_dead} #{pane_pid}'],
        text=True)
    return [int(pid) for name, dead, pid in (line.rsplit(' ', 2) for line in text.splitlines())
            if name == DEPENDENCY and dead == '0']


def inventory():
    import pynvml as nv
    rows = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    readings = {int(i): (uuid.strip(), int(used)) for i, uuid, used in
                (line.split(',') for line in rows.splitlines())}
    nv.nvmlInit()
    try:
        result = {}
        for i, uuid in GPU_UUID.items():
            identity, used = readings[i]
            if identity != uuid:
                raise RuntimeError(f'Physical GPU {i} has changed identity')
            handle = nv.nvmlDeviceGetHandleByUUID(uuid)
            pids = {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)}
            try:
                pids.update(p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(handle))
            except nv.NVMLError_NotSupported:
                pass
            result[i] = (used, pids)
        return result
    finally:
        nv.nvmlShutdown()


async def available_after_dependency():
    sessions = set()
    while True:
        panes = active_panes()
        for pid in panes:
            try:
                sessions.add(os.getsid(pid))
            except ProcessLookupError:
                pass
        if not panes:
            devices = inventory()
            remaining = set()
            for used, pids in devices.values():
                for pid in pids:
                    try:
                        remaining.add(os.getsid(pid))
                    except ProcessLookupError:
                        pass
            free = [i for i, (used, pids) in devices.items() if used <= 128 and not pids]
            if free and sessions.isdisjoint(remaining):
                return free
        # Only the start depends on this condition. Nothing reads workload progress.
        await asyncio.sleep(15)


def worker(gpu, cfg, port=None):
    # Reuse the exact executable, flags, tokenizer and UUID/process check of the measured engine.
    sys.path.insert(0, str(ENGINE))
    import engine_probe
    # The Birget environment and model snapshots moved together in December.
    system = engine_probe.bench.DATA / 'system'
    if (system / 'venvs/ratsynth-qwen4-vllm/bin/vllm').is_file():
        engine_probe.BASE = system
        engine_probe.MODEL = system / 'models/Qwen/Qwen4-35B-A3B' / engine_probe.REV
    engine_probe.bench.GPU_UUID.update(GPU_UUID)
    streams = cfg['max_num_seqs']
    widths = [str(n) for n in (224,288,320,352,400,432,448,464,480,496,544,560,576,608) if n <= streams]
    launcher = ENGINE / 'serve-20k/serve_fp8.py'
    sys.argv = [str(launcher), '--gpu', str(gpu), '--port', str(port or 19240 + gpu),
                '--context-length', '65536', '--streams', str(streams), '--moe-backend', 'humming',
                '--host-ple', '--recurrent-state', 'bfloat16', '--memory-fraction', '0.97',
                '--prefill-tokens', str(cfg['max_num_batched_tokens']), '--stream-interval', '8',
                '--capture-widths', *widths]
    try:
        runpy.run_path(str(launcher), run_name='__main__')
    except RuntimeError as exc:
        if str(exc).startswith(f'GPU {gpu} occupied,'):
            print(str(exc), flush=True)
            raise SystemExit(BUSY)
        raise


def link_to_parent(pid):
    # This Linux setting survives exec. A forcibly killed supervisor also releases its children.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
    if os.getppid() != pid:
        raise SystemExit('Owner exited before the child was launched')


async def spawn(role, gpus, log=None):
    return await asyncio.create_subprocess_exec(
        sys.executable, str(Path(__file__).resolve()), role, '--parent', str(os.getpid()),
        '--gpus', *map(str, gpus), cwd=ROOT, start_new_session=True,
        stdout=log, stderr=asyncio.subprocess.STDOUT)


async def ready(session, gpu, proc, cfg, run):
    base = f'http://127.0.0.1:{19240 + gpu}/v1'
    while proc.returncode is None:
        try:
            await check_endpoint(session, base, cfg, run)
            # A matching model on an occupied port could belong to another job.
            import psutil
            listeners = subprocess.check_output(['ss', '-H', '-lntp', f'sport = :{19240 + gpu}'], text=True)
            for pid in map(int, re.findall(r'\bpid=(\d+)', listeners)):
                try:
                    if pid == proc.pid or any(p.pid == proc.pid for p in psutil.Process(pid).parents()):
                        return True
                except psutil.NoSuchProcess:
                    pass
            raise RuntimeError(f'GPU {gpu} endpoint is not owned by its newly started worker')
        except (aiohttp.ClientError, TimeoutError):
            await asyncio.sleep(2)
    if proc.returncode == BUSY:
        return False
    raise RuntimeError(f'GPU {gpu} worker exited {proc.returncode} during startup; see gpu-{gpu}.log')


async def stop_worker(proc):
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 60)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()


def gateway(session, ports):
    loads = dict.fromkeys(ports, 0)

    async def proxy(request):
        body = await request.read()
        headers = {k: request.headers[k] for k in ('Content-Type', 'Accept') if k in request.headers}
        for port in sorted(loads, key=loads.get):
            loads[port] += 1
            try:
                try:
                    response = await session.request(request.method, f'http://127.0.0.1:{port}{request.rel_url}',
                                                     data=body, headers=headers, allow_redirects=False)
                except (aiohttp.ClientConnectorError, ConnectionError):
                    continue
                async with response:
                    if response.status == 503:
                        continue
                    result = web.StreamResponse(status=response.status, headers={
                        k: response.headers[k] for k in ('Content-Type','Content-Encoding','Cache-Control')
                        if k in response.headers})
                    await result.prepare(request)
                    async for chunk in response.content.iter_any():
                        await result.write(chunk)
                    await result.write_eof()
                    return result
            finally:
                loads[port] -= 1
        raise web.HTTPServiceUnavailable()

    app = web.Application(client_max_size=16 * 1024**2)
    app.router.add_route('*', '/{path:.*}', proxy)
    return web.AppRunner(app, access_log=None)


async def serve_and_generate(config):
    cfg, run = config['local_articles'], config['run']
    gpus = await available_after_dependency()
    workers, waits = {}, []
    client = router = None
    with ExitStack() as logs:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), auto_decompress=False,
                                         timeout=aiohttp.ClientTimeout(total=None, sock_connect=5)) as session:
            try:
                while not workers:
                    for gpu in gpus:
                        log = logs.enter_context((FOLDER / f'gpu-{gpu}.log').open('ab'))
                        workers[gpu] = await spawn('worker', [gpu], log)
                    live = await asyncio.gather(*(ready(session, g, p, cfg, run) for g,p in workers.items()))
                    workers = {g:p for (g,p), ok in zip(workers.items(), live) if ok}
                    if not workers:
                        gpus = await available_after_dependency()
                selected = list(workers)
                actual = select_replicas(cfg, selected)
                router = gateway(session, [19240 + gpu for gpu in selected])
                await router.setup()
                await web.TCPSite(router, '127.0.0.1', 19240).start()
                save(FOLDER / 'launch.json', dict(started_utc=time.time(), gpus=selected,
                     unavailable_gpus=sorted(GPU_UUID.keys()-workers.keys()), concurrency=actual['concurrency'],
                     replica_urls=actual['replica_urls'], target=run['target_pretrain_docs']))
                print(f'Launching {NAME} on GPUs {selected} with {actual["concurrency"]} client slots', flush=True)
                client = await spawn('client', selected)
                client_wait = asyncio.create_task(client.wait())
                waits = [client_wait, *(asyncio.create_task(p.wait()) for p in workers.values())]
                done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                if client_wait not in done or client_wait.result() != 0:
                    raise RuntimeError(f'Client or worker exited early: client={client.returncode}, '
                                       f'workers={[(g,p.returncode) for g,p in workers.items()]}')
            finally:
                if client is not None and client.returncode is None:
                    client.terminate()
                    await client.wait()  # drain admitted visits with the surviving backends available
                for task in waits:
                    task.cancel()
                if router is not None:
                    await router.cleanup()
                await asyncio.gather(*(stop_worker(p) for p in workers.values()))


async def supervise(config):
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        loop.add_signal_handler(sig, task.cancel)
    with (FOLDER / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline = json.loads((FOLDER / 'capacity.json').read_bytes())
        run = config['run']
        if (not run.get('exhaust_article_rotation') or run['target_sft_docs'] != 0
                or baseline['weights'] != run['dialogue_source_weights']
                or baseline['target'] != run['target_pretrain_docs']):
            raise ValueError('Run settings differ from the verified cap audit')
        if (FOLDER / 'final.json').is_file():
            print('This cap run already completed', flush=True)
            return
        save(FOLDER / 'dependency.json', dict(name=NAME, dependency=DEPENDENCY, armed_utc=time.time(),
             allowed_gpus=list(GPU_UUID), target=baseline['target']))
        await serve_and_generate(config)
        from batch_plan import STORE
        receipt = json.loads((STORE / 'qwen-run.json').read_bytes())
        if receipt['state'] == 'Paused':
            return
        from audit_qwen_capacity import audit
        final = audit()
        if (receipt['state'] not in ('Complete','Eligible records exhausted') or receipt['in_flight']
                or final['remaining'] or final['saved_articles'] != receipt['saved_total']
                or final['dialogues'] != baseline['dialogues']):
            raise RuntimeError('Completion failed the independent corpus and per-record cap audit')
        save(FOLDER / 'final.json', dict(**final, initial_target=baseline['target'],
             new_articles=final['saved_articles']-baseline['saved_articles'], completed_utc=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run','worker','client','serve'))
    parser.add_argument('--gpus', type=int, choices=GPU_UUID, nargs='+')
    parser.add_argument('--parent', type=int)
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'configs/config.json').read_bytes())
    if args.role == 'serve':
        if not args.gpus or len(args.gpus) != 1:
            parser.error('Specify one empty GPU for the standalone endpoint')
        worker(args.gpus[0], cfg['local_articles'], port=19240)
        return
    if args.role == 'run':
        asyncio.run(supervise(cfg))
        return
    if not args.parent or not args.gpus or (args.role == 'worker' and len(args.gpus) != 1):
        parser.error('A child requires its supervisor PID and assigned GPU indices')
    link_to_parent(args.parent)
    if args.role == 'worker':
        worker(args.gpus[0], cfg['local_articles'])
    else:
        os.execv(sys.executable, [sys.executable, str(ROOT / 'scripts/generate_articles.py'),
                                  '--replica-gpus', *map(str, args.gpus)])


if __name__ == '__main__':
    main()
