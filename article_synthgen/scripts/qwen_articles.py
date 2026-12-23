"""Continuous local Qwen article generation using the shared rotation, export and ledger."""
import asyncio
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import fcntl
import json
from pathlib import Path
import re
import signal
import sqlite3
import time
from urllib.parse import urlparse

import aiohttp

from article_rotation import REFUSAL
import corpus_viewer
from qwen_visit_groups import VisitGroups
from batch_plan import EXPORT, OUT, ROOT, STORE, identity
from generate import response_format
from generate_articles import Corpus, LOCAL, archive_summary, article_line, validated_article
from generate_corpus import save

PROVIDER = 'local-vllm'
IN_FLIGHT = 'Local Qwen request in flight'
FORMAT = response_format('article')
TRAILING_CITATION = re.compile(r'(?:\s*\[(?:\^[-\w.]+|\d+(?:\s*[-,]\s*\d+)*)\](?:\([^()\n]+\))?)+$')
CLOSERS = '"\'’”»›)]}*_\u00a0'
ENDED = re.compile(r'[.!?。！？]$')


def complete_article(content):
    article = validated_article(content)
    ending = article['text'].strip()
    # Permit a closed code/math appendix after a complete prose sentence.
    appendix = re.search(r'\n\s*(`{3,}|~{3,}|\$\$)[^\n]*\n[\s\S]*?\n\1\s*$', ending)
    if appendix:
        ending = ending[:appendix.start()].rstrip()
    while ending:
        tail = TRAILING_CITATION.sub('', ending).rstrip()
        tail = re.sub(r'</(?:p|i|b|em|strong|blockquote)>$', '', tail, flags=re.I).rstrip()
        if tail != ending:
            ending = tail
            continue
        if ending[-1] in CLOSERS:
            ending = ending[:-1].rstrip()
            continue
        break
    last_line = ending.split('\n')[-1].lstrip()
    if (not ENDED.search(ending) or ending.endswith('...') or last_line.startswith('#')
            or re.search(r'\b(?:because|such as|in order to|e\.g|i\.e|viz)\.$', ending, re.I)):
        raise ValueError('Article ends without a complete sentence')
    return article


def payload(row, cfg, run):
    return dict(model=cfg['model'],
                messages=[{'role':'system','content':row['system_prompt']},
                          {'role':'user','content':row['user_input']}],
                chat_template_kwargs={'enable_thinking':False,'reasoning_effort':'off'},
                response_format=FORMAT, max_tokens=run['max_tokens'], temperature=1.0,
                top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)


def article(row, body, cfg, run):
    if body['model'] != cfg['model']:
        raise RuntimeError(f"Unexpected served model {body['model']}")
    choice = body['choices'][0]
    message = choice['message']
    if message.get('refusal') or choice['finish_reason'] in ('content_filter','refusal'):
        raise ValueError(REFUSAL)
    if choice['finish_reason'] != 'stop':
        raise ValueError('Finish reason ' + str(choice['finish_reason']))
    usage = body['usage']
    if (message.get('reasoning') or message.get('reasoning_content')
            or (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')):
        raise ValueError('Unexpected reasoning with thinking disabled')
    content = message['content']
    parsed = complete_article(content)
    return dict(row, kind='article', model=run['model'], model_revision=run['model_revision'],
                response_model=body['model'], provider=PROVIDER, provider_message_id=body['id'],
                reasoning_mode='off', effort_level='off', finish_reason='stop', usage=usage,
                model_output=content, **parsed)


class QwenCorpus(Corpus):
    in_flight = IN_FLIGHT

    def matches_checkpoint(self, job, doc):
        scheduled = json.loads(self.db.execute('SELECT data FROM jobs WHERE id=?',(job['id'],)).fetchone()[0])
        return (all(doc.get(k) == v for k,v in scheduled.items())
                and identity(doc, 'article') == job['uid'] and doc['source'] == job['source']
                and doc['rank'] == job['rank'] and doc['model'] == self.run['model']
                and doc['model_revision'] == self.run['model_revision'] and doc['provider'] == PROVIDER
                and doc['provider_message_id'] and doc['reasoning_mode'] == 'off' and doc['finish_reason'] == 'stop'
                and complete_article(doc['model_output'])['text'] == doc['text'])

    visits = None
    viewer_error = None

    def reserved_counts(self, remaining):
        counts = super().reserved_counts(remaining)
        if self.visits:
            counts.update(self.visits.counts)
        return counts

    def snapshot(self, state, rate, force=False):
        previous = self.last_snapshot
        super().snapshot(state, rate, force)
        if self.last_snapshot != previous:
            progress = dict(state=state, model=self.run['model'], failed=len(self.failures),
                            targets={s:g['target'] for s,g in self.groups.items()})
            try:
                corpus_viewer.update(self.db, EXPORT, OUT/'viewer', progress)
                self.viewer_error = None
            except (OSError, ValueError) as exc:
                if self.viewer_error != str(exc):
                    print(f'Viewer index update failed: {exc}',flush=True)
                self.viewer_error = str(exc)

    def reserve_turns(self, turns):
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO article_dispatch(job,available) VALUES(?,?)', turns)

    def claim_many(self, count):
        turns = []
        for _ in range(min(count, len(self.queue))):
            job, _ = self.queue.popleft()
            turns.append((job, self.queue.mask_at_pop))
        self.reserve_turns(turns)
        return self.admit([job for job,_ in turns])

    def admit(self, job_ids):
        jobs = []
        for job in job_ids:
            row = json.loads(self.db.execute('SELECT data FROM jobs WHERE id=?',(job,)).fetchone()[0])
            jobs.append((job,row))
        with self.db:
            changed = self.db.executemany(
                "UPDATE jobs SET tries=1,error=?,model=?,provider=?,effort='off' WHERE id=? AND kind='article' "
                'AND tries=0 AND chars IS NULL AND current_batch IS NULL',
                [(IN_FLIGHT, self.run['model'], PROVIDER, job_id) for job_id,_ in jobs]).rowcount
            if changed != len(jobs):
                raise RuntimeError('An article reservation was unavailable')
        self.active.update((job,row['source']) for job,row in jobs)
        return jobs

    def failed(self, job_id, error):
        super().failed(job_id,error)
        if error==REFUSAL and self.visits:
            source,record = self.db.execute('SELECT source,record FROM jobs WHERE id=?',(job_id,)).fetchone()
            self.visits.discard_declined(source,record)

    def unadmitted(self, job_id, source):
        with self.db:
            changed = self.db.execute('UPDATE jobs SET tries=0,error=NULL WHERE id=? AND error=?',
                                      (job_id, IN_FLIGHT)).rowcount
            if changed != 1:
                raise RuntimeError('Lost ownership of an unadmitted request')
        self.queue.appendleft((job_id, source))


async def check_endpoint(session, base, cfg, run):
    async with session.get(base+'/models', timeout=aiohttp.ClientTimeout(total=10)) as response:
        response.raise_for_status()
        models = (await response.json())['data']
    if not any(m['id']==cfg['model'] and Path(m['root']).name==run['model_revision']
               and m['max_model_len']>=65536 for m in models):
        raise RuntimeError('Local endpoint has an unexpected model, revision or context limit')


async def wait_for_servers(session, base, cfg, run):
    # This is a one-time dependency check when the same launch command starts cold workers.
    endpoints = list(dict.fromkeys([base, *cfg.get('replica_urls', [])]))
    deadline = time.monotonic() + 600
    while True:
        try:
            await asyncio.gather(*(check_endpoint(session, url, cfg, run) for url in endpoints))
            return
        except (aiohttp.ClientError, TimeoutError):
            if time.monotonic() >= deadline:
                raise RuntimeError('Qwen workers did not become ready; rerun the VPS launch command')
            await asyncio.sleep(2)


async def request(session, base, row, cfg, run):
    try:
        async with session.post(base+'/chat/completions', json=payload(row,cfg,run), allow_redirects=False) as response:
            if response.status != 200:
                detail = (await response.text())[:1500].lower()
                if response.status == 400 and any(s in detail for s in ('maximum context','context length','too long','input tokens','max_model_len')):
                    return 'failed', 'Input exceeds model context'
                if response.status in (429,503):
                    return 'unadmitted', f'Endpoint unavailable (HTTP {response.status})'
                return 'halt', f'Endpoint HTTP {response.status}'
            raw = await response.json()
        return 'saved', article(row, raw, cfg, run)
    except aiohttp.ClientConnectorError:
        return 'unadmitted', 'Could not connect to the endpoint'
    except (aiohttp.ClientError, TimeoutError, ConnectionError) as exc:
        detail = f'Response interrupted on {urlparse(base).port}: {type(exc).__name__}: {str(exc)[:160]}'
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as probe:
                await check_endpoint(probe,base,cfg,run)
        except (aiohttp.ClientError, TimeoutError, OSError, RuntimeError, ValueError, KeyError):
            return 'halt', detail
        # Only the health probe is repeated. The admitted generation has one terminal outcome.
        return 'failed', detail
    except RuntimeError as exc:
        return 'halt', str(exc)[:200]
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return 'failed', str(exc)[:300]


def identical_prompts(rows, jobs):
    prompts = defaultdict(list)
    for job in jobs:
        row = rows[job]
        prompts[row['system_prompt'],row['user_input']].append(job)
    return prompts.values()


class Measurements:
    def __init__(self):
        self.events = Counter()
        self.errors = Counter()
        self.replica_saves = Counter()
        self.group_sizes = Counter()
        self.write_seconds = 0.0
        self.started = time.monotonic()
        self.utc = time.time()

    def receipt(self, store, initial, target, state):
        elapsed = time.monotonic() - self.started
        return dict(state=state, started_utc=self.utc, updated_utc=time.time(), elapsed_seconds=elapsed,
                    initial_saved=initial, saved_total=store.saved, run_target=target, corpus_target=store.target, concurrency=self.concurrency,
                    remaining_capacity=len(store.queue)+len(store.active)+(store.visits.size if isinstance(store.visits,VisitGroups) else 0), in_flight=len(store.active),
                    valid_articles_hour=(store.saved-initial)*3600/max(elapsed,.001),
                    save_seconds=self.write_seconds, events=dict(self.events), errors=dict(self.errors),
                    saves_by_replica=dict(self.replica_saves), visits_by_group_size=dict(self.group_sizes))


def select_replicas(cfg, gpus):
    if gpus is None:
        return cfg
    urls = [f'http://127.0.0.1:{19240 + gpu}/v1' for gpu in gpus]
    configured = cfg['replica_urls']
    if (not urls or len(set(urls)) != len(urls) or not set(urls) <= set(configured)
            or any(gpu not in range(1, 7) for gpu in gpus)):
        raise ValueError('Invalid selection of local Qwen replicas')
    slots, extra = divmod(cfg['concurrency'], len(configured))
    concurrency = sum(slots + (configured.index(url) < extra) for url in urls)
    return dict(cfg, replica_urls=urls, concurrency=concurrency, active_gpus=gpus)


async def generate(store, cfg, stop_at=None):
    base = cfg['base_url'].rstrip('/')
    limit = cfg['concurrency']
    initial = store.saved
    target = min(store.target, stop_at if stop_at is not None else store.target)
    stats = Measurements()
    output = STORE/(f'qwen-smoke-{target}.json' if stop_at is not None else 'qwen-run.json')
    endpoints = cfg.get('replica_urls') or [base]
    grouped = 'replica_urls' in cfg
    if grouped:
        if any(urlparse(url).hostname!='127.0.0.1' for url in endpoints):
            raise ValueError('Qwen replicas must use loopback')
        store.visits = VisitGroups(store,len(endpoints),cfg.get('compare_group_widths') or cfg['visit_group_size'],
                                  read_ahead=3*limit)
    per_replica = [limit//len(endpoints)+(i<limit%len(endpoints)) for i in range(len(endpoints))]
    if grouped and min(per_replica)<store.visits.width:
        raise ValueError('Insufficient concurrency for a complete visit group')
    busy = Counter()
    pending = {}
    stop = asyncio.Event()
    resize = asyncio.Event()
    blocker = None
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    if grouped:
        loop.add_signal_handler(signal.SIGUSR1,resize.set)
    timeout = aiohttp.ClientTimeout(total=cfg['request_timeout'],sock_connect=30)
    connector = aiohttp.TCPConnector(limit=0 if grouped else limit,force_close=grouped)
    stats.concurrency = limit
    archive_summary()
    async with aiohttp.ClientSession(connector=connector,timeout=timeout) as session:
        await wait_for_servers(session, base, cfg, store.run)
        store.snapshot('Running',stats,True)
        save(output,stats.receipt(store,initial,target,'Running'))
        while pending or (store.saved<target and (store.queue or (grouped and store.visits.size)) and not stop.is_set()):
            if resize.is_set():
                resize.clear()
                configured = json.loads((ROOT/'configs/config.json').read_bytes())['local_articles']
                capacity = select_replicas(configured, cfg.get('active_gpus'))['concurrency']
                if type(capacity) is not int or capacity//len(endpoints)<store.visits.width:
                    raise ValueError('Invalid requested concurrency')
                limit = capacity
                per_replica = [limit//len(endpoints)+(i<limit%len(endpoints)) for i in range(len(endpoints))]
                stats.concurrency = limit
                store.visits.read_ahead = 3*limit
                print(f'Applied client concurrency {limit}; admitted requests will finish',flush=True)
            remaining = target-store.saved-len(pending)
            if remaining > 0 and len(pending)<limit and not stop.is_set():
                if grouped:
                    room = [max(0,capacity-busy[i]) for i,capacity in enumerate(per_replica)]
                    groups = store.visits.fill(room, remaining)
                    rows = dict(store.admit([job for _,jobs in groups for job in jobs])) if groups else {}
                    for slot,jobs in groups:
                        for siblings in identical_prompts(rows,jobs):
                            stats.group_sizes[len(siblings)] += len(siblings)
                            for job in siblings:
                                task = asyncio.create_task(request(session,endpoints[slot],rows[job],cfg,store.run))
                                pending[task] = (job,slot,len(siblings))
                                busy[slot] += 1
                else:
                    for job,row in store.claim_many(min(limit-len(pending),remaining)):
                        task = asyncio.create_task(request(session,base,row,cfg,store.run))
                        pending[task] = (job,0,1)
                        busy[0] += 1
            if not pending:
                if grouped and remaining and (store.queue or store.visits.size) and not stop.is_set():
                    continue
                break
            done,_ = await asyncio.wait(pending,return_when=asyncio.FIRST_COMPLETED)
            saves = []
            lines = {}
            for task in done:
                job_id,slot,width = pending.pop(task)
                busy[slot] -= 1
                source = store.active.pop(job_id)
                status, result = task.result()
                if status == 'saved':
                    if grouped:
                        result.update(replica_port=urlparse(endpoints[slot]).port,visit_group_size=width)
                    # JSON can decode a lone escaped surrogate into a Python string.
                    # Validate the whole export line before any file or count changes.
                    try:
                        lines[job_id] = article_line(result)
                    except UnicodeEncodeError:
                        status, result = 'failed', 'Article sample contains an unpaired Unicode surrogate'
                if status == 'saved':
                    saves.append((job_id,result))
                    if grouped:
                        stats.replica_saves[result['replica_port']] += 1
                elif status == 'unadmitted':
                    store.unadmitted(job_id,source)
                else:
                    store.failed(job_id,result)
                    store.failures.append(job_id)
                    stats.errors[result] += 1
                if status in ('halt','unadmitted'):
                    blocker = result
                    stop.set()
                stats.events[status] += 1
            if saves:
                start = time.monotonic()
                store.persist_many(saves,lines=lines)
                stats.write_seconds += time.monotonic()-start
                for _,doc in saves:
                    store.groups[doc['source']]['article'][doc['rank']] = len(doc['text'])
                    stats.events['output_tokens'] += doc['usage']['completion_tokens']
                store.saved += len(saves)
            previous = store.last_snapshot
            state = 'Stopping' if stop.is_set() else 'Running'
            store.snapshot(state,stats)
            if store.last_snapshot != previous:
                save(output,stats.receipt(store,initial,target,state))
    state = ('Complete' if store.saved>=store.target else 'Smoke complete' if store.saved>=target
             else 'Paused' if stop.is_set() else 'Plan exhausted')
    if state == 'Plan exhausted' and store.run.get('exhaust_article_rotation'):
        state = 'Eligible records exhausted'
    store.snapshot(state,stats,True)
    report = stats.receipt(store,initial,target,state)
    save(output,report)
    print(json.dumps(report),flush=True)
    if blocker:
        raise RuntimeError(blocker)
    if state=='Plan exhausted':
        raise RuntimeError('Eligible rotations exhausted before target')


def main(config, args):
    run, cfg = config['run'], config['local_articles']
    cfg = select_replicas(cfg, getattr(args, 'replica_gpus', None))
    if getattr(args,'compare_group_widths',None):
        cfg = dict(cfg,compare_group_widths=args.compare_group_widths)
    if (run['target_sft_docs'] != 0 or cfg['enable_thinking'] or run['effort_level'] != 'off'
            or urlparse(cfg['base_url']).hostname != '127.0.0.1' or not run['model_revision']):
        raise ValueError('Expected the loopback Qwen endpoint, pinned revision, reasoning off and articles only')
    with ExitStack() as stack:
        for lock in (STORE/'.lock', OUT/'.lock', LOCAL/'.lock'):
            fcntl.flock(stack.enter_context(lock.open('a')), fcntl.LOCK_EX|fcntl.LOCK_NB)
        db = stack.enter_context(closing(sqlite3.connect(STORE/'batch.sqlite3')))
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA cache_size=-196608')
        db.execute('PRAGMA synchronous=FULL')
        db.execute("CREATE INDEX IF NOT EXISTS article_errors ON jobs(error,source,record) WHERE kind='article' AND error IS NOT NULL")
        export = stack.enter_context(EXPORT['article'].open('r+b'))
        store = QwenCorpus(db,export,run)
        if args.prepare_only:
            print(f'Offline verification: {store.saved:,} saved, {len(store.queue):,} eligible, target {store.target:,}',flush=True)
            return
        asyncio.run(generate(store,cfg,args.stop_at))
