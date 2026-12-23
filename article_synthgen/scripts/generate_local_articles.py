"""Generate resumable article samples on birget's local, OpenAI-compatible inference server."""
import asyncio
from collections import Counter
from contextlib import closing
import fcntl
import heapq
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import time

import aiohttp

from generate import ROOT, extract, response_format
from generate_corpus import OUT, save
from local_article_plan import DATABASE, STORE, prepare


def sample_path(source, rank):
    return OUT / 'samples' / source / 'article' / f'{rank}.json'


class ArticleStore:
    def __init__(self, db, export, model):
        self.db, self.export, self.model = db, export, model
        boundary = int(db.execute("SELECT value FROM meta WHERE key='export_bytes'").fetchone()[0])
        if export.seek(0, os.SEEK_END) < boundary:
            raise ValueError('Article export is shorter than its durable checkpoint')
        export.truncate(boundary)
        export.seek(boundary)
        self.pending = db.execute('SELECT retry_at,seq FROM jobs WHERE chars IS NULL').fetchall()
        heapq.heapify(self.pending)
        self.groups = {}
        self.completed = 0
        for source, rank, chars in db.execute('SELECT source,rank,chars FROM jobs ORDER BY seq'):
            group = self.groups.setdefault(source, {'target':0, 'article':{}, 'dialogue':{}})
            group['target'] += 1
            if chars is not None:
                group['article'][rank] = chars
                self.completed += 1
        self.last_snapshot = 0

    def snapshot(self, state, force=False):
        now = time.monotonic()
        if force or now-self.last_snapshot >= 15:
            retrying = self.db.execute('SELECT count(*) FROM jobs WHERE chars IS NULL AND retry_at>0').fetchone()[0]
            save(OUT/'article_summary.json',dict(state=state,kinds=['article'],model=self.model,retrying=retrying,
                 updated=int(time.time()),sources=self.groups,failed=[]))
            self.last_snapshot = now

    def load(self, seq):
        rank, generation, data = self.db.execute(
            'SELECT j.rank,j.generation,i.data FROM jobs j JOIN inputs i ON i.id=j.input_id WHERE j.seq=?',
            (seq,)).fetchone()
        row = json.loads(data)
        row.update(rank=rank, generation_idx=generation)
        row['system_prompt'] = row.pop('system_prompts')['article']
        return row

    def retry(self, seq, error):
        tries = self.db.execute('SELECT tries FROM jobs WHERE seq=?',(seq,)).fetchone()[0]+1
        when = time.time()+min(3600, 10*2**min(tries-1,9))
        with self.db:
            self.db.execute('UPDATE jobs SET tries=?,retry_at=?,error=? WHERE seq=?',
                            (tries,when,str(error)[:400],seq))
        heapq.heappush(self.pending,(when,seq))
        if tries in (1,3,8):
            print(f'Retry article {seq} (attempt {tries}): {str(error)[:280]}',flush=True)

    def commit(self, seq, row):
        dest = sample_path(row['source'],row['rank'])
        save(dest,row)
        line = dest.read_bytes()
        # Commit the export first. On restart, discard any uncommitted tail and
        # adopt the already-written sample rather than issuing a duplicate request.
        self.export.write(line)
        self.export.flush()
        os.fsync(self.export.fileno())
        chars=len(row['text'])
        with self.db:
            self.db.execute('UPDATE jobs SET chars=?,error=NULL,retry_at=0 WHERE seq=?',(chars,seq))
            self.db.execute("UPDATE meta SET value=? WHERE key='export_bytes'",(str(self.export.tell()),))
        self.groups[row['source']]['article'][row['rank']]=chars
        self.completed+=1
        self.snapshot('Running', self.completed<=2)
        if self.completed<=2 or self.completed%100==0:
            print(f'Saved {self.completed:,} articles; latest {row["source"]}/{row["rank"]}',flush=True)


async def fetch_article(session, cfg, row, max_tokens):
    url=cfg['base_url'].rstrip('/')
    payload=dict(model=cfg['model'],max_tokens=max_tokens,
                 chat_template_kwargs={'enable_thinking':cfg['enable_thinking']},
                 response_format=response_format('article'),
                 messages=[{'role':'system','content':row['system_prompt']},
                           {'role':'user','content':row['user_input']}])
    # Most records fit at the normal cap. If the server reports a context
    # overflow, count this particular chat and reserve the remaining tokens.
    for attempt in range(2):
        async with session.post(url+'/chat/completions',json=payload) as resp:
            if resp.status != 200:
                error=(await resp.text())[:900]
                if resp.status==400 and attempt==0 and re.search(r'context length|context window|input tokens',error,re.I):
                    async with session.post(url+'/tokenize',json={
                        'model':cfg['model'],'messages':payload['messages'],
                        'chat_template_kwargs':payload['chat_template_kwargs']}) as token_resp:
                        token_resp.raise_for_status()
                        counts=await token_resp.json()
                    available=counts['max_model_len']-counts['count']-16
                    if available<256:
                        raise ValueError(f'Article input exceeds server context: {available} tokens left')
                    payload['max_tokens']=min(max_tokens,available)
                    continue
                if resp.status==429 or resp.status>=500:
                    raise ConnectionError(f'Local inference HTTP {resp.status}: {error}')
                raise ValueError(f'Local inference HTTP {resp.status}: {error}')
            result=await resp.json(content_type=None)
            break
    choice=result['choices'][0]
    if result.get('model')!=cfg['model'] or choice.get('finish_reason')!='stop':
        raise ValueError(f'Unexpected model or incomplete response: {result.get("model")}, {choice.get("finish_reason")}')
    content=choice['message']['content']
    parsed=extract('article',content)
    return dict(row,kind='article',model=cfg['model'],response_model=result['model'],provider='birget local',
                enable_thinking=cfg['enable_thinking'],model_output=content,**parsed)


async def generate(config, db, export):
    cfg=config['local_articles']
    store=ArticleStore(db,export,cfg['model'])
    if not store.pending:
        store.snapshot('Complete',True)
        return
    concurrency=cfg['concurrency']
    stopping=asyncio.Event()
    loop=asyncio.get_running_loop()
    connector=aiohttp.TCPConnector(limit=concurrency)
    timeout=aiohttp.ClientTimeout(total=cfg['request_timeout'],connect=60)
    workers=[]
    def stop():
        stopping.set()
        for task in workers: task.cancel()
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        loop.add_signal_handler(sig,stop)
    async with aiohttp.ClientSession(connector=connector,timeout=timeout) as session:
        async def one(seq):
            row=store.load(seq)
            path=sample_path(row['source'],row['rank'])
            if path.exists():
                saved=json.loads(path.read_text())
                for key in ('source','record_id','rank','generation_idx','user_input','system_prompt'):
                    if saved[key]!=row[key]:
                        raise RuntimeError(f'Unexpected article checkpoint at {path}')
                if saved['model']!=cfg['model'] or saved['text']!=extract('article',saved['model_output'])['text']:
                    raise RuntimeError(f'Invalid article checkpoint at {path}')
                row=saved
            else:
                row=await fetch_article(session,cfg,row,config['run']['max_tokens'])
            store.commit(seq,row)

        available=asyncio.Event()
        available.set()
        recovery=asyncio.Lock()

        async def recover_endpoint():
            async with recovery:
                delay=10
                while not available.is_set():
                    await asyncio.sleep(delay)
                    try:
                        async with session.get(cfg['base_url'].rstrip('/')+'/models',
                                               timeout=aiohttp.ClientTimeout(total=15)) as reply:
                            reply.raise_for_status()
                            if any(m['id']==cfg['model'] for m in (await reply.json())['data']):
                                available.set()
                    except (aiohttp.ClientError,TimeoutError,KeyError,ValueError):
                        pass
                    delay=min(120,delay*2)

        async def worker():
            while store.pending and not stopping.is_set():
                if not available.is_set():
                    await recover_endpoint()
                    if not store.pending: return
                when,seq=heapq.heappop(store.pending)
                await asyncio.sleep(max(0,when-time.time()))
                try:
                    await one(seq)
                except (aiohttp.ClientError,TimeoutError,ConnectionError) as exc:
                    store.retry(seq,exc)
                    available.clear()
                except (ValueError,KeyError,IndexError) as exc:
                    store.retry(seq,exc)

        store.snapshot('Running',True)
        try:
            # Validate the complete article path before filling the server queue.
            if store.completed==0:
                _,seq=heapq.heappop(store.pending)
                first = asyncio.create_task(one(seq))
                workers.append(first)
                await first
                workers.clear()
            if not stopping.is_set():
                print(f'Using {concurrency} concurrent local requests',flush=True)
                workers.extend(asyncio.create_task(worker()) for _ in range(min(concurrency,len(store.pending))))
                await asyncio.gather(*workers)
        except asyncio.CancelledError:
            if not stopping.is_set():
                raise
        finally:
            left=db.execute('SELECT count(*) FROM jobs WHERE chars IS NULL').fetchone()[0]
            store.snapshot('Stopped' if left else 'Complete',True)


def main():
    config=json.loads((ROOT/'configs/config.json').read_text())
    if config['run'].get('corpus_mode') in ('anthropic_articles', 'local_qwen_articles'):
        print('Article generation uses scripts/generate_articles.py.')
        return
    STORE.mkdir(parents=True,exist_ok=True)
    with (STORE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(config)
        with closing(sqlite3.connect(DATABASE)) as db, (OUT/'pretrain.jsonl').open('a+b') as export:
            asyncio.run(generate(config,db,export))


if __name__=='__main__':
    main()
