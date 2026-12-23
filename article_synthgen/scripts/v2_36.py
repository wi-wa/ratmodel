"""Standalone 36-visit production on new V2 parents with the original Qwen writer."""
import asyncio
import fcntl
import os
import signal
import time

import aiohttp
import orjson as j

from qwen_articles import check_endpoint, request
from v2_36_inputs import RUN, LOCAL, MODEL, CAP, WIDTH, TARGET, EXPECTED, V2, check, save
from v2_36_ledger import Store
from v2_36_server import GPUS, PORTS, URLS, cap, receipt_path
from v2_inputs import validation
from v2_pilot import metrics


def server(gpu):
    info = j.loads(receipt_path(gpu).read_bytes())
    check((info['gpu'],info['uuid'],info['url'],info['revision']) ==
          (gpu,cap.GPU_UUID[gpu],URLS[gpu],MODEL['model_revision']), 'Unexpected server')
    check(info['state']=='ready' and time.time()-info['time']<60,f'GPU {gpu} offline')
    os.kill(info['worker'],0)
    return info['worker']


def receipt(store,state,slots,stats,loads):
    now = time.time()
    combined = {k:sum(m.get(k,0) for m in stats.values()) for k in (
        'generation_tokens_total','prompt_tokens_total','prefix_cache_hits_total',
        'prefix_cache_queries_total','num_requests_running','num_preemptions_total','decode_per_s')}
    combined.update(time=now,kv_cache_usage_perc=max((v['kv_cache_usage_perc'] for v in stats.values()),default=0))
    doc = dict(state=state,pid=os.getpid(),time=now,started=store.created,release=V2.name,
               target=TARGET,saved=store.saved,tokens=store.tokens,remaining_tokens=max(0,TARGET-store.tokens),
               parents=EXPECTED,visited=len(store.tried),completed_parents=sum(n==CAP for n in store.counts.values()),
               blocked=len(store.blocked),failed=sum(store.errors.values()),errors=store.errors.most_common(12),
               cap=CAP,group_size=WIDTH,inflight=sum(store.active.values()),slots=sum(slots.values()),
               gpus=list(GPUS),model=MODEL['model'],revision=MODEL['model_revision'],thinking=False,
               export_bytes=store.boundary,metrics=combined,
               replicas={str(g):dict(stats.get(g,{}),slots=slots[g],inflight=loads[g]) for g in GPUS})
    save(RUN/'status.json',doc)
    print(j.dumps(doc).decode(),flush=True)
    return doc


def dispatch(store, session, slots, loads, pending):
    # A full visit stays on one replica so its eight requests share the prefix.
    for gpu in GPUS:
        spare = slots[gpu] - loads[gpu]
        budget = max(WIDTH, (TARGET-store.tokens)//2000) - len(pending)
        room = min(spare,budget)
        if room<=0:
            continue
        for job,row in store.reserve(room):
            task = asyncio.create_task(request(session,URLS[gpu],row,LOCAL,MODEL))
            pending[task] = (job,row['record_id'],gpu)
            loads[gpu] += 1


async def generate(store,session,stop):
    check(LOCAL['visit_group_size']==WIDTH and not LOCAL['enable_thinking'], 'Changed production configuration')
    owners = {g:server(g) for g in GPUS}
    await asyncio.gather(*(check_endpoint(session,URLS[g],LOCAL,MODEL) for g in GPUS))
    slots = dict.fromkeys(GPUS,256)
    loads = dict.fromkeys(GPUS,0)
    pending, stats = {}, {}
    last = 0
    reason = None
    while True:
        if time.monotonic()-last>=10:
            last = time.monotonic()
            results = await asyncio.gather(*(metrics(session,URLS[g]) for g in GPUS),return_exceptions=True)
            for g,m in zip(GPUS,results):
                try:
                    check(server(g)==owners[g],f'GPU {g} replica changed')
                except (OSError,RuntimeError,ValueError) as exc:
                    reason = str(exc)
                    stop.set()
                if isinstance(m,BaseException):
                    continue
                m['time'] = time.time()
                prev = stats.get(g)
                if prev:
                    elapsed = max(m['time']-prev['time'],.01)
                    m['decode_per_s'] = round((m['generation_tokens_total']-prev['generation_tokens_total'])/elapsed,1)
                    if m['num_preemptions_total']>prev['num_preemptions_total'] or m['kv_cache_usage_perc']>.92:
                        slots[g] = max(64,slots[g]-32)
                    elif m['kv_cache_usage_perc']<.77 and m['num_requests_running']>=slots[g]*.7:
                        slots[g] = min(256,slots[g]+16)
                stats[g] = m
            receipt(store,'draining' if stop.is_set() else 'running',slots,stats,loads)
        if not stop.is_set() and store.tokens<TARGET:
            dispatch(store,session,slots,loads,pending)
        if not pending:
            break
        done,_ = await asyncio.wait(pending,timeout=2,return_when=asyncio.FIRST_COMPLETED)
        results = []
        for task in done:
            job,cid,gpu = pending.pop(task)
            loads[gpu] -= 1
            state,result = task.result()
            if state=='saved':
                result.update(replica_port=PORTS[gpu])
            elif state in ('halt','unadmitted'):
                reason = result
                stop.set()
            results.append((job,cid,state,result))
        if results:
            store.finish(results)
    check(not store.active and not any(loads.values()), 'Lost pending requests')
    if reason:
        receipt(store,'paused',slots,stats,loads)
        raise RuntimeError(reason)
    if stop.is_set():
        receipt(store,'paused',slots,stats,loads)
        return
    check(store.tokens>=TARGET or not store.queue, 'Premature stop')
    status = 'token target reached' if store.tokens>=TARGET else 'eligible visits exhausted'
    save(RUN/'finished.json',receipt(store,status,slots,stats,loads))


async def main():
    with (RUN/'client.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/'finished.json').exists():
            return
        stop = asyncio.Event()
        for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(sig,stop.set)
        validation()
        timeout = aiohttp.ClientTimeout(total=LOCAL['request_timeout'],sock_connect=30)
        with Store() as store:
            async with aiohttp.ClientSession(timeout=timeout,
                    connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
                await generate(store,session,stop)


if __name__ == '__main__':
    os.umask(0o077)
    asyncio.run(main())
