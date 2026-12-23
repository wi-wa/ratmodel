"""Run a two-provider OpenRouter batch pilot, then fill the configured corpus totals."""
import argparse
import asyncio
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, closing
import fcntl
import json
import os
import sqlite3
import ssl
import time
import uuid

import aiohttp

from batch_plan import STORE, EXPORT, ROOT, OUT, chars, migrate_batch_accounts, path, prepare, snapshot
from generate import BIRGET_DATA, MWDF_KEY_FILE, extract, read_key_file, response_format
from generate_corpus import dialogue_turn_bounds, save
from local_article_plan import STORE as LOCAL

BASE = 'https://openrouter.ai/api/v1/batches'
SUBMISSION_ACCOUNT = 'lwsynthgen'
KEY_FILES = {
    'mwdf': MWDF_KEY_FILE,
    SUBMISSION_ACCOUNT: BIRGET_DATA / '.secrets/lwsynthgen_openrouter.env',
}
TERMINAL = {'completed','failed','expired','cancelled'}
# Both the public alias and OpenRouter's dated canonical slug identify the same release.
CANONICAL = {
    'deepseek/deepseek-v4.1-flash-1017':'deepseek/deepseek-v4.1-flash-20261017',
    'anthropic/claude-sonnet-5.5':'anthropic/claude-sonnet-5.5-20260928',
}


def same_model(received, requested):
    return received.removesuffix(':batch') in {requested,CANONICAL.get(requested)}


class HttpError(Exception):
    def __init__(self, code, message):
        super().__init__(f'HTTP {code}: {message}')
        self.code = code


@asynccontextmanager
async def account_sessions(accounts):
    tls = ssl.create_default_context()
    if not tls.get_ca_certs():
        tls.load_verify_locations('/etc/pki/tls/certs/ca-bundle.crt')
    async with AsyncExitStack() as stack:
        sessions = {}
        for account in accounts:
            headers = {'Authorization':'Bearer '+read_key_file(KEY_FILES[account])}
            sessions[account] = await stack.enter_async_context(aiohttp.ClientSession(
                headers=headers, connector=aiohttp.TCPConnector(ssl=tls),
                timeout=aiohttp.ClientTimeout(total=180)))
        yield sessions


async def api(session, method, suffix='', **kwargs):
    for attempt in range(5):
        try:
            async with session.request(method,BASE+suffix,**kwargs) as reply:
                if reply.status >= 400:
                    try:
                        message = (await reply.text())[:1200]
                    except (aiohttp.ClientError, TimeoutError):
                        # An interrupted error body still has a definite HTTP status.
                        message = reply.reason or 'Incomplete error response'
                    raise HttpError(reply.status,message)
                return await reply.json(content_type=None)
        except (aiohttp.ClientError,TimeoutError,HttpError) as exc:
            if method != 'GET' or attempt == 4 or (isinstance(exc,HttpError) and exc.code < 500 and exc.code != 429):
                raise
            await asyncio.sleep(2**attempt)


def rows(db, token):
    return db.execute('SELECT j.* FROM jobs j JOIN members m ON m.job=j.id WHERE m.token=? ORDER BY j.id',(token,)).fetchall()


def cid(token, job):
    return f'lws-{token}-{job}'


def reserve(db, cfg, pilot, limit):
    cond = 'chars IS NULL AND current_batch IS NULL AND tries < ?' + (' AND pilot=1' if pilot else '')
    group = db.execute('SELECT j.model,j.provider FROM jobs j WHERE '+cond+
                       " GROUP BY j.model,j.provider ORDER BY (SELECT count(*) FROM batches b WHERE b.model=j.model"
                       " AND b.state IN ('accepted','prepared','submitting')),min(j.tries),min(j.id) LIMIT 1",
                       (cfg['max_attempts'],)).fetchone()
    if not group:
        return None
    token = uuid.uuid4().hex
    with db:
        jobs = db.execute('SELECT id FROM jobs WHERE model=? AND provider=? AND '+cond+' ORDER BY tries,id LIMIT ?',
                          (*group,cfg['max_attempts'],limit)).fetchall()
        db.execute("INSERT INTO batches(token,model,provider,created,state,account) VALUES(?,?,?,?,'prepared',?)",
                   (token,*group,time.time(),SUBMISSION_ACCOUNT))
        db.executemany('INSERT INTO members VALUES(?,?)',[(token,j[0]) for j in jobs])
        db.executemany('UPDATE jobs SET current_batch=? WHERE id=?',[(token,j[0]) for j in jobs])
    return token


def release(db, token, error):
    with db:
        db.execute("UPDATE batches SET state='rejected',error=? WHERE token=?",(str(error),token))
        db.execute('UPDATE jobs SET current_batch=NULL WHERE current_batch=?',(token,))


def attach(db, token, remote):
    with db:
        db.execute("UPDATE batches SET remote=?,state='accepted',error=NULL WHERE token=?",(remote,token))
    print(f'Accepted {token} as {remote}',flush=True)


async def submit(db, session, token, config):
    jobs = rows(db,token)
    if any(j['tries'] >= config['batch']['max_attempts'] for j in jobs):
        # The cap may have been lowered while this batch was prepared locally.
        release(db,token,'Attempt cap changed before submission')
        return
    requests = []
    for job in jobs:
        r = json.loads(job['data'])
        body = dict(max_tokens=config['run']['max_tokens'],reasoning={'effort':job['effort']},
                    response_format=response_format(job['kind'],dialogue_turn_bounds(r)),
                    messages=[dict(role='system',content=r['system_prompt']),dict(role='user',content=r['user_input'])])
        requests.append(dict(custom_id=cid(token,job['id']),body=body))
    first = jobs[0]
    payload = dict(endpoint='/v1/chat/completions',model=first['model'],
                   provider=dict(only=[first['provider']],allow_fallbacks=False),requests=requests)
    # If the connection dies after acceptance, recover the ID from remote results by
    # our unique token. Never repeat a POST with an unknown outcome.
    with db:
        db.execute("UPDATE batches SET state='submitting',created=?,account=? WHERE token=?",
                   (time.time(),SUBMISSION_ACCOUNT,token))
    try:
        result = await api(session,'POST',json=payload)
        attach(db,token,result['id'])
        return True
    except HttpError as exc:
        if exc.code >= 500 or exc.code == 408:
            print(f'Uncertain submission {token}: {exc}',flush=True)
            return
        release(db,token,exc)
        if exc.code == 413 and len(jobs)>1:
            config['batch']['requests_per_batch'] = min(config['batch']['requests_per_batch'],max(1,len(jobs)//2))
        elif exc.code == 429:
            config['batch']['backoff_until'] = time.time()+60
            print(f'Provider rate limit; delaying submissions: {exc}',flush=True)
        else:
            raise
    except (aiohttp.ClientError,TimeoutError,KeyError,ValueError) as exc:
        print(f'Uncertain submission {token}: {exc}',flush=True)


async def reconcile(db, session, batches):
    # Compare all unknown POST outcomes against one listing. Only matching custom
    # IDs confirm ownership of an unacknowledged submission.
    unknown = {b['token']:b for b in batches}
    if not unknown:
        return
    known = {r[0] for r in db.execute('SELECT remote FROM batches WHERE remote IS NOT NULL')}
    earliest = min(b['created'] for b in batches)
    params = {'limit':100,'created_after':int(earliest)-300}
    while True:
        page = await api(session,'GET',params=params)
        for item in page['data']:
            if item['id'] in known or item['status'] not in TERMINAL:
                continue
            if not any(same_model(item['model'], b['model']) for b in unknown.values()):
                continue
            result = await api(session,'GET','/'+item['id']+'/results',params={'limit':1})
            for row in result['data']:
                parts = row['custom_id'].split('-',2)
                if len(parts)==3 and parts[0]=='lws' and parts[1] in unknown:
                    batch = unknown.pop(parts[1])
                    check_route(item,batch)
                    attach(db,batch['token'],item['id'])
                    break
        if not unknown or not page['has_more']:
            break
        params['after'] = page['last_id']
    for batch in unknown.values():
        if time.time()-batch['created'] > 26*3600:
            raise RuntimeError(f'Could not reconcile submission {batch["token"]}; inspect OpenRouter before resubmitting')


def check_route(obj,batch):
    model = obj.get('model')
    provider = obj.get('provider')
    if model and not same_model(model,batch['model']):
        raise RuntimeError(f'Unexpected model {model} for {batch["remote"]}')
    if provider and provider.lower().replace(' ','-') != batch['provider']:
        raise RuntimeError(f'Unexpected provider {provider} for {batch["remote"]}')


def ingest(db,batch,info,results):
    expected = {cid(batch['token'],j['id']):j for j in rows(db,batch['token'])}
    seen = {}
    for item in results:
        key = item['custom_id']
        if key not in expected or key in seen:
            raise ValueError(f'Unknown or duplicate custom_id {key}')
        seen[key]=item
    successes = 0
    errors = []
    with ExitStack() as stack, db:
        exports = {}
        for key,job in expected.items():
            item = seen.get(key)
            r = json.loads(job['data'])
            k = job['kind']
            try:
                if item is None or item.get('error') or not item.get('response'):
                    raise ValueError(str((item or {}).get('error') or info.get('error') or 'Missing result'))
                resp = item['response']
                if resp.get('status_code',200) != 200:
                    raise ValueError(f'Result HTTP {resp.get("status_code")}')
                body = resp['body']
                check_route(body,batch)
                provider = body.get('provider') or info.get('provider')
                model = body.get('model') or info.get('model')
                if not provider or not model:
                    raise RuntimeError('Batch did not identify serving provider and model')
                choice = body['choices'][0]
                if choice['finish_reason'] != 'stop':
                    raise ValueError(f'Incomplete finish {choice["finish_reason"]}')
                content = choice['message']['content']
                parsed = extract(k,content,dialogue_turn_bounds(r))
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                errors.append(str(exc)[:400])
                db.execute('UPDATE jobs SET current_batch=NULL,tries=tries+1,error=? WHERE id=?',(errors[-1],job['id']))
                continue
            r.update(kind=k,model=job['model'],response_model=model,provider=provider,effort_level=job['effort'],
                     batch_id=batch['remote'],batch_custom_id=key,model_output=content,**parsed)
            dest = path(r['source'],k,r['rank'])
            if dest.exists() and json.loads(dest.read_bytes()) != r:
                raise RuntimeError(f'Existing sample differs at {dest}')
            save(dest,r)
            if k not in exports:
                exports[k] = stack.enter_context(EXPORT[k].open('ab'))
            exports[k].write(dest.read_bytes())
            db.execute('UPDATE jobs SET chars=?,current_batch=NULL,tries=tries+1,error=NULL WHERE id=?',
                       (chars(parsed,k),job['id']))
            successes += 1
        for k,f in exports.items():
            f.flush()
            os.fsync(f.fileno())
            db.execute('UPDATE meta SET value=? WHERE key=?',(str(f.tell()),k))
        db.execute("UPDATE batches SET state='imported',error=? WHERE token=?",(info['status'],batch['token']))
    print(f'{batch["remote"]} {batch["model"]}: saved {successes}/{len(expected)}; errors {errors[:2]}',flush=True)


async def collect(db,session,batch):
    info = await api(session,'GET','/'+batch['remote'])
    check_route(info,batch)
    if info['status'] not in TERMINAL:
        return False
    results = info.get('results')
    returned_count = sum(info['request_counts'].get(k,0) for k in ('completed','failed'))
    if info['status'] == 'cancelled' and not returned_count and results is None:
        results = []
    if results is None or len(results) < returned_count:
        results = []
        params = {'limit':500}
        while True:
            page = await api(session,'GET','/'+batch['remote']+'/results',params=params)
            results.extend(page['data'])
            if not page['has_more']:
                break
            params['cursor'] = page['next_cursor']
    try:
        ingest(db,batch,info,results)
    except BaseException:
        # A sibling may import another batch before the process exits. Restore each
        # export boundary here as well as on startup to keep its append position safe.
        for kind, dest in EXPORT.items():
            boundary = int(db.execute('SELECT value FROM meta WHERE key=?',(kind,)).fetchone()[0])
            if dest.stat().st_size > boundary:
                with dest.open('r+b') as f:
                    f.truncate(boundary)
                    os.fsync(f.fileno())
        raise
    return True


async def all_checked(tasks):
    results = await asyncio.gather(*tasks,return_exceptions=True)
    for result in results:
        if isinstance(result,BaseException):
            raise result
    return results


async def collect_accepted(db, sessions, batches):
    return await all_checked(collect(db,sessions[b['account']],b) for b in batches if b['state']=='accepted')


async def collect_once(db,config):
    batches = db.execute("SELECT * FROM batches WHERE state='accepted'").fetchall()
    async with account_sessions({b['account'] for b in batches}) as sessions:
        await collect_accepted(db,sessions,batches)
    snapshot(db,'Batch stopped',config['batch']['max_attempts'])


async def drain(db,config,deadline):
    """Only collect accepted work. At the deadline cancel outstanding provider batches."""
    cap = config['batch']['max_attempts']
    snapshot(db,'Collecting accepted batches',cap)
    def active():
        return db.execute("SELECT * FROM batches WHERE state='accepted'").fetchall()

    async with account_sessions({b['account'] for b in active()}) as sessions:
        async def cancel_remaining():
            await asyncio.sleep(max(0,deadline-time.time()))
            async def cancel(b):
                session = sessions[b['account']]
                try:
                    result = await api(session,'POST','/'+b['remote']+'/cancel')
                    print('Cancellation requested',b['remote'],result.get('status'),flush=True)
                    return None
                except HttpError as exc:
                    info = await api(session,'GET','/'+b['remote'])
                    if info['status'] in TERMINAL:
                        return None
                    print('Cancellation rejected',b['remote'],str(exc),flush=True)
                    return (b['remote'],str(exc))
            return [error for error in await asyncio.gather(*(cancel(b) for b in active())) if error]

        timer = asyncio.create_task(cancel_remaining())
        try:
            while active():
                changed = await collect_accepted(db,sessions,active())
                if any(changed):
                    snapshot(db,'Collecting accepted batches',cap)
                if timer.done() and timer.result():
                    raise RuntimeError('OpenRouter could not cancel remaining batches. See cancellation responses.')
                if active():
                    await asyncio.sleep(8)
        finally:
            if not timer.done():
                timer.cancel()
            await asyncio.gather(timer,return_exceptions=True)
            snapshot(db,'Batch stopped',cap)


async def fill_slots(db, session, config, pilot, active, window):
    cfg = config['batch']
    prepared = [b['token'] for b in active if b['state']=='prepared']
    slots = cfg['concurrent_batches'] - (len(active) - len(prepared))
    while slots > 0 and time.time() >= cfg.get('backoff_until',0):
        size = min(window,slots)
        new, prepared = prepared[:size], prepared[size:]
        for _ in range(size-len(new)):
            token = reserve(db,cfg,pilot,cfg['requests_per_batch'])
            if token is None:
                break
            new.append(token)
        if not new:
            break
        accepted = await all_checked(submit(db,session,t,config) for t in new)
        if not all(accepted):
            # After a rejection, probe with one POST before filling the remote queue.
            return 1
        slots -= len(new)
        window = min(cfg['concurrent_batches'], 2*len(new))
    return window


async def run(db,config,submit_pilot_only):
    cfg = config['batch']
    accounts = {r[0] for r in db.execute("SELECT DISTINCT account FROM batches WHERE state IN ('accepted','submitting')")}
    async with account_sessions(accounts | {SUBMISSION_ACCOUNT}) as sessions:
        previous = None
        submit_window = 1
        while True:
            pending = db.execute('SELECT count(*),coalesce(sum(pilot),0) FROM jobs WHERE chars IS NULL '
                                 'AND (current_batch IS NOT NULL OR tries < ?)', (cfg['max_attempts'],)).fetchone()
            pilot = bool(pending[1])
            phase = 'Batch pilot' if pilot else 'Batch generation'
            if phase != previous or not pending[0]:
                snapshot(db,phase,cfg['max_attempts'])
                print(phase, 'remaining',tuple(pending),flush=True)
                previous = phase
            if not pending[0] or (submit_pilot_only and not pilot):
                return
            active = db.execute("SELECT * FROM batches WHERE state IN ('accepted','submitting','prepared')").fetchall()
            changed = await collect_accepted(db,sessions,active)
            if any(changed):
                snapshot(db,phase,cfg['max_attempts'])
                continue
            for account, session in sessions.items():
                await reconcile(db,session,[b for b in active if b['state']=='submitting' and b['account']==account])
            submit_window = await fill_slots(db,sessions[SUBMISSION_ACCOUNT],config,pilot,active,submit_window)
            if submit_pilot_only:
                if not db.execute('SELECT 1 FROM jobs WHERE pilot=1 AND current_batch IS NULL AND chars IS NULL '
                                  'AND tries < ? LIMIT 1',(cfg['max_attempts'],)).fetchone():
                    return
            await asyncio.sleep(cfg['result_check_seconds'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--submit-pilot-only',action='store_true')
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--collect-only',action='store_true',help='Fetch accepted results once and exit')
    mode.add_argument('--drain-until',type=float,metavar='UNIX_TIME',
                        help='Collect accepted batches only, cancelling outstanding batches at this timestamp')
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/config.json').read_text())
    if config['run'].get('corpus_mode') in ('anthropic_articles', 'local_qwen_articles') and args.drain_until is None and not args.collect_only:
        print('Article-only generation uses scripts/generate_articles.py.',flush=True)
        return
    if args.drain_until is None and not args.collect_only and not config['batch'].get('enabled', True):
        print('Batch generation is disabled in configs/config.json.', flush=True)
        return
    STORE.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        for lock in (STORE/'.lock',OUT/'.lock',LOCAL/'.lock'):
            lock.parent.mkdir(exist_ok=True,parents=True)
            fcntl.flock(stack.enter_context(lock.open('a')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        db=stack.enter_context(closing(sqlite3.connect(STORE/'batch.sqlite3')))
        db.row_factory=sqlite3.Row
        if args.drain_until is not None:
            migrate_batch_accounts(db)
            asyncio.run(drain(db,config,args.drain_until))
            return
        if args.collect_only:
            if config['run'].get('corpus_mode') in ('anthropic_articles', 'local_qwen_articles'):
                if db.execute("SELECT 1 FROM batches WHERE state='accepted' LIMIT 1").fetchone():
                    raise RuntimeError('Outstanding OpenRouter work must be reconciled before using the article corpus')
                print('No accepted OpenRouter batches remain.',flush=True)
            else:
                prepare(db,config)
                asyncio.run(collect_once(db,config))
            return
        prepare(db,config)
        if args.prepare_only:
            snapshot(db,'Batch prepared',config['batch']['max_attempts'])
            return
        try:
            asyncio.run(run(db,config,args.submit_pilot_only))
        except BaseException:
            snapshot(db,'Batch stopped',config['batch']['max_attempts'])
            raise


if __name__=='__main__':
    main()
