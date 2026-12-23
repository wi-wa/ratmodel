"""Continue the existing source rotation with article-only Anthropic Messages requests."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack, closing
from datetime import timezone
from email.utils import parsedate_to_datetime
import fcntl
import json
import os
import re
from itertools import islice
import signal
import sqlite3
import ssl
import sys
import time

import aiohttp

from article_rotation import REFUSAL, SIGNATURE_KEY, later_visit, remaining_queue, signature
from batch_plan import EXPORT, OUT, ROOT, STORE, identity, path
from generate import BIRGET_DATA, extract, read_key_file, response_format
from generate_corpus import save
from local_article_plan import STORE as LOCAL

URL = 'https://api.anthropic.com/v1/messages'
KEY_FILE = BIRGET_DATA / '.secrets/lwsynthgen_anthropic.env'
IN_FLIGHT = 'Direct Anthropic request in flight'
SCHEMA = response_format('article')['json_schema']['schema']
MIN_ARTICLE_BODY_CHARS = 1000


def is_json_article(text):
    """Recognize a serialized object or array occupying the entire article or body."""
    fence = re.fullmatch(r'(`{3,}|~{3,})(?:json)?[ \t]*\n(.*?)\n\1', text, re.I | re.S)
    candidate = fence.group(2).strip() if fence else text
    for _ in range(2):
        if not candidate.startswith(('{', '[', '"')):
            return False
        try:
            value = json.loads(candidate)
        except ValueError:
            return False
        if not isinstance(value, str):
            return isinstance(value, (dict, list))
        candidate = value.strip()
    return False


def validated_article(content):
    parsed = extract('article', content)
    text = parsed['text']
    if is_json_article(text):
        raise ValueError('Nested JSON in place of article prose')
    lines = text.splitlines()
    first = lines[0].strip()
    # A short first line on its own is usually the requested title. One-paragraph
    # essays can have no separate title, and their prose still counts.
    if len(lines) > 1 and len(first) <= 240:
        lines = lines[1:]
    body = '\n'.join(line for line in lines if not re.match(r'^\s{0,3}#{1,6}(?:\s|$)', line)
                     and not re.fullmatch(r'\s*[-=_*]{3,}\s*', line)).strip()
    if is_json_article(body):
        raise ValueError('Nested JSON in place of article prose')
    if len(' '.join(body.split())) < MIN_ARTICLE_BODY_CHARS:
        raise ValueError(f'Article body under {MIN_ARTICLE_BODY_CHARS} characters')
    return parsed


def article_line(doc):
    return (json.dumps(doc, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def payload(row, run):
    return dict(model=run['model'], max_tokens=run['max_tokens'], system=row['system_prompt'],
                output_config=dict(effort=run['effort_level'], format=dict(type='json_schema', schema=SCHEMA)),
                messages=[{'role': 'user', 'content': row['user_input']}])


def article(row, body, run):
    model = body['model']
    if model != run['model'] and not model.startswith(run['model'] + '-'):
        raise ValueError('Unexpected response model')
    if body.get('stop_reason') != 'end_turn':
        raise ValueError('Stop reason ' + str(body.get('stop_reason')))
    content = ''.join(block['text'] for block in body['content'] if block['type'] == 'text')
    parsed = validated_article(content)
    return dict(row, kind='article', model=run['model'], response_model=model, provider='anthropic',
                provider_message_id=body['id'], effort_level=run['effort_level'], usage=body.get('usage', {}),
                model_output=content, **parsed)


def retry_delay(value):
    try:
        return max(0., float(value))
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            return max(0., date.replace(tzinfo=date.tzinfo or timezone.utc).timestamp() - time.time())
        except (TypeError, ValueError, AttributeError):
            return 1.


def billing_error(status, detail):
    message = detail.lower()
    return status == 402 or any(term in message for term in (
        'billing', 'credit balance', 'insufficient credit', 'insufficient_quota', 'out of credit',
        'insufficient funds', 'payment required', 'spend limit', 'spending limit', 'purchase credits'))


class RateLimit:
    """Pace admissions against output, input, and request quotas, sharing provider backoff."""
    def __init__(self, limits):
        self.limits = limits
        self.output_mean = 1800.
        self.input_ratio = 0.25
        self.available = [time.monotonic()] * 3
        self.blocked_until = 0.
        self.last_limit_log = 0.
        self.in_http = 0
        self.server_limit = limits['max_open_requests']
        self.probe_at = float('inf')
        self.slot_freed = asyncio.Event()
        self.lock = asyncio.Lock()
        self.events = Counter()

    async def admit(self, input_chars, stop):
        async with self.lock:
            while not stop.is_set():
                now = time.monotonic()
                if now >= self.probe_at:
                    self.server_limit = min(self.limits['max_open_requests'], self.server_limit + 1)
                    self.probe_at = now + 15
                if self.in_http >= self.server_limit:
                    self.slot_freed.clear()
                    await self.slot_freed.wait()
                    continue
                delay = max(self.blocked_until, *self.available) - now
                if delay <= 0:
                    costs = (1 / self.limits['requests_per_minute'],
                             input_chars * self.input_ratio / self.limits['input_tokens_per_minute'],
                             self.output_mean / self.limits['output_tokens_per_minute'])
                    # Each quota accrues independently. Small prompts leave input capacity
                    # available for the next long one while the output budget paces the stream.
                    self.available = [max(now - 2., free) + 60 * cost
                                      for free, cost in zip(self.available, costs)]
                    self.in_http += 1
                    return True
                try:
                    await asyncio.wait_for(stop.wait(), delay)
                except asyncio.TimeoutError:
                    pass
        return False

    def limited(self, headers, detail):
        self.events['429'] += 1
        now = time.monotonic()
        delay = retry_delay(headers.get('retry-after'))
        concurrent = 'concurren' in detail.lower()
        if concurrent:
            # A completed message frees a provider slot for a different record immediately.
            # The rejected record itself still waits its full Retry-After.
            explicit = re.search(r'(\d[\d,]*)\s+(?:simultaneous|concurrent)\s+(?:requests|messages)|'
                                 r'concurren(?:t requests?|cy)(?: limit)?\s+(?:of |is |is set to )(\d[\d,]*)',
                                 detail, re.I)
            if explicit:
                limit = int(next(v for v in explicit.groups() if v).replace(',', ''))
                self.server_limit = max(1, min(limit, self.limits['max_open_requests']))
                self.probe_at = float('inf')
            else:
                self.server_limit = max(1, min(self.server_limit, self.in_http - 1))
                self.probe_at = now + 15
        else:
            self.blocked_until = max(self.blocked_until, now + delay)
        if now - self.last_limit_log > 60:
            self.last_limit_log = now
            quotas = {k.lower():v for k,v in headers.items() if k.lower().startswith('anthropic-ratelimit-')}
            reason = next((s for s in ('input tokens', 'output tokens', 'requests per minute',
                                       'concurrent', 'acceleration') if s in detail.lower()), 'rate limit')
            print(f'Anthropic 429 ({reason}), Retry-After {delay:g}s, effective concurrency '
                  f'{self.server_limit}; {quotas}', flush=True)
        return delay if concurrent else 0.

    def finished(self):
        self.in_http -= 1
        self.slot_freed.set()

    def observe(self, usage, input_chars):
        if usage.get('output_tokens'):
            self.output_mean += (usage['output_tokens'] - self.output_mean) / 48
        if usage.get('input_tokens'):
            self.input_ratio += (usage['input_tokens'] / input_chars - self.input_ratio) / 48
        self.events['input_tokens'] += usage.get('input_tokens', 0)
        self.events['output_tokens'] += usage.get('output_tokens', 0)


class Corpus:
    in_flight = IN_FLIGHT

    def __init__(self, db, export, run):
        self.db, self.export, self.run = db, export, run
        self.queue = None
        if db.execute("SELECT 1 FROM meta WHERE key='article_quarantine_in_progress'").fetchone():
            raise RuntimeError('Finish scripts/quarantine_haiku_articles.py before opening the article export')
        if db.execute("SELECT 1 FROM batches WHERE state IN ('accepted','prepared','submitting') LIMIT 1").fetchone():
            raise RuntimeError('The OpenRouter ledger has outstanding work')
        boundary = int(db.execute("SELECT value FROM meta WHERE key='article'").fetchone()[0])
        size = export.seek(0, os.SEEK_END)
        if size < boundary:
            raise RuntimeError('Article export is shorter than its committed checkpoint')
        if size > boundary:
            export.truncate(boundary)
            export.flush()
            os.fsync(export.fileno())
            export.seek(boundary)
        for job in db.execute("SELECT id,uid,source,rank FROM jobs WHERE kind='article' AND error=?", (self.in_flight,)).fetchall():
            dest = path(job['source'], 'article', job['rank'])
            if dest.exists():
                doc = json.loads(dest.read_bytes())
                if not self.matches_checkpoint(job, doc):
                    raise RuntimeError('Uncommitted sample does not match its job')
                self.persist(job['id'], doc)
            else:
                self.failed(job['id'], 'Interrupted after dispatch; outcome unknown')
        self.groups = {}
        self.saved = 0
        self.failures = []
        for job in db.execute("SELECT id,source,rank,chars,tries FROM jobs WHERE kind='article' ORDER BY id"):
            g = self.groups.setdefault(job['source'], dict(article={}, dialogue={}, target=0))
            if job['chars'] is not None:
                g['article'][job['rank']] = job['chars']
                self.saved += 1
            elif job['tries']:
                self.failures.append(job['id'])
        self.queue = remaining_queue(db, run, self.saved)
        for source in self.queue.sources:
            self.groups.setdefault(source, dict(article={}, dialogue={}, target=0))
        self.target = run['target_pretrain_docs']
        self.active = {}
        self.last_snapshot = 0.

    def matches_checkpoint(self, job, doc):
        return (identity(doc, 'article') == job['uid'] and doc['model'] == self.run['model']
                and doc['source'] == job['source'] and doc['rank'] == job['rank']
                and doc['provider'] == 'anthropic' and doc['provider_message_id']
                and validated_article(doc['model_output'])['text'] == doc['text'])

    def reserve(self, job_id):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO article_dispatch(job,available) VALUES(?,?)',
                            (job_id,self.queue.mask_at_pop))

    def claim(self, job_id, source, record):
        if (source,record) in self.queue.declined:
            return False
        with self.db:
            count = self.db.execute("UPDATE jobs SET tries=1,error=?,model=?,provider='anthropic',effort=? "
                                    "WHERE id=? AND kind='article' AND chars IS NULL AND tries=0 AND current_batch IS NULL",
                                    (IN_FLIGHT, self.run['model'], self.run['effort_level'], job_id)).rowcount
            if count != 1:
                raise RuntimeError(f'Article job {job_id} was not available')

    def release_rejection(self, job_id):
        with self.db:
            self.db.execute("UPDATE jobs SET tries=0,error=NULL WHERE id=? AND error=?", (job_id, IN_FLIGHT))

    def failed(self, job_id, error):
        followup = None
        with self.db:
            changed = self.db.execute('UPDATE jobs SET error=? WHERE id=? AND error=?',
                                      (error[:350],job_id,self.in_flight)).rowcount
            if changed != 1:
                raise RuntimeError(f'Lost ownership of failed article {job_id}')
            source,record = self.db.execute('SELECT source,record FROM jobs WHERE id=?',(job_id,)).fetchone()
            if self.queue is None:
                stored = self.db.execute('SELECT value FROM meta WHERE key=?',(SIGNATURE_KEY,)).fetchone()
                same_plan = stored and stored[0]==signature(self.run['dialogue_source_weights'])
                declined = self.db.execute("SELECT 1 FROM jobs WHERE kind='article' AND source=? AND record=? AND error=? LIMIT 1",
                                           (source,record,REFUSAL)).fetchone()
            else:
                same_plan = True
                declined = (source,record) in self.queue.declined
            if same_plan and error!=REFUSAL and not declined:
                followup = later_visit(self.db,job_id,self.run)
        if self.queue is not None:
            if error==REFUSAL:
                self.queue.decline(source,record)
            elif followup:
                self.queue.append(*followup)

    def persist(self, job_id, doc):
        self.persist_many([(job_id, doc)])

    def persist_many(self, results, lines=None):
        """Make the samples durable, then the export, then the SQLite checkpoint."""
        if not results:
            return
        updates = []
        directories = set()
        for job_id, doc in results:
            dest = path(doc['source'], 'article', doc['rank'])
            if dest.exists():
                with dest.open('rb') as sample:
                    line = sample.read()
                    os.fsync(sample.fileno())
                if json.loads(line) != doc:
                    raise RuntimeError(f'Existing article differs at {dest}')
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix('.tmp')
                line = article_line(doc) if lines is None else lines[job_id]
                with tmp.open('wb') as sample:
                    sample.write(line)
                    sample.flush()
                    os.fsync(sample.fileno())
                tmp.replace(dest)
            directories.add(dest.parent)
            self.export.write(line)
            updates.append((len(doc['text']), job_id, self.in_flight))
        for directory in directories:
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self.export.flush()
        os.fsync(self.export.fileno())
        with self.db:
            changed = self.db.executemany("UPDATE jobs SET chars=?,error=NULL WHERE id=? AND error=? AND chars IS NULL",
                                          updates).rowcount
            if changed != len(updates):
                raise RuntimeError('Lost ownership of an article before commit')
            self.db.execute("UPDATE meta SET value=? WHERE key='article'", (str(self.export.tell()),))

    def reserved_counts(self, remaining):
        return Counter(islice(self.active.values(), remaining))

    def snapshot(self, state, rate, force=False):
        if not force and time.monotonic() - self.last_snapshot < 12:
            return
        for group in self.groups.values():
            group['target'] = len(group['article'])
        remaining = max(0, self.target - self.saved)
        active = self.reserved_counts(remaining)
        planned = self.queue.projected_counts(remaining - sum(active.values()))
        for source, n in (active + planned).items():
            self.groups[source]['target'] += n
        save(OUT/'article_summary.json', dict(state=state, kinds=['article'], model=self.run['model'],
             sources=self.groups, failed=self.failures, updated=int(time.time())))
        self.last_snapshot = time.monotonic()
        print(f"{state}: {self.saved}/{self.target} articles, {len(self.active)} outstanding, "
              f"{len(self.queue)} in plan, {dict(rate.events)}", flush=True)


async def request(store, session, job_id, rate, stop):
    raw = store.db.execute('SELECT data FROM jobs WHERE id=?', (job_id,)).fetchone()[0]
    row = json.loads(raw)
    body = payload(row, store.run)
    length = max(1, len(row['system_prompt']) + len(row['user_input']))
    while await rate.admit(length, stop):
        if store.claim(job_id,row['source'],str(row['record_id'])) is False:
            rate.finished()
            return 'unavailable', None
        retry_after = None
        try:
            async with session.post(URL, json=body, allow_redirects=False) as response:
                if response.status != 200:
                    detail = await response.text()
                    billing = billing_error(response.status, detail)
                    input_error = any(v in detail.lower() for v in ('too long', 'too many tokens', 'context window'))
                    if billing or response.status in {401,403,404} or (response.status == 400 and not input_error):
                        reason = 'billing or credit limit' if billing else 'check account, model and request configuration'
                        message = f'Anthropic HTTP {response.status}: {reason}'
                        first = not stop.is_set()
                        stop.set()
                        store.release_rejection(job_id)
                        if first:
                            print(message, file=sys.stderr, flush=True)
                        return 'blocked', message
                    if response.status != 429:
                        raise ValueError(f'Anthropic HTTP {response.status}')
                    retry_after = rate.limited(response.headers, detail)
                    store.release_rejection(job_id)
                else:
                    reply = await response.json(content_type=None)
                    rate.observe(reply.get('usage', {}), length)
                    doc = article(row, reply, store.run)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            msg = str(exc)[:250]
            store.failed(job_id, msg)
            return 'skipped', msg
        finally:
            rate.finished()
        if retry_after is not None:
            if retry_after:
                await asyncio.sleep(retry_after)
            continue
        store.persist(job_id, doc)
        store.groups[doc['source']]['article'][doc['rank']] = len(doc['text'])
        store.saved += 1
        return 'saved', None
    return 'released', None


def archive_summary():
    summary = OUT / 'summary.json'
    obj = json.loads(summary.read_bytes())
    if (obj.get('state') == 'Complete' and obj.get('model') == 'Archived dialogues'
            and all(g['target'] == len(g['dialogue']) for g in obj['sources'].values())):
        return
    for group in obj['sources'].values():
        group['target'] = len(group['dialogue'])
    obj.update(state='Complete', model='Archived dialogues', updated=int(time.time()))
    save(summary, obj)


async def generate(store, config, key):
    cfg = config['anthropic']
    rate = RateLimit(cfg)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    tls = ssl.create_default_context()
    if not tls.get_ca_certs():
        tls.load_verify_locations('/etc/pki/tls/certs/ca-bundle.crt')
    connector = aiohttp.TCPConnector(limit=cfg['max_open_requests'], ssl=tls)
    headers = {'x-api-key': key, 'anthropic-version': cfg['api_version'], 'content-type': 'application/json'}
    timeout = aiohttp.ClientTimeout(total=cfg['request_timeout'])
    pending = {}
    blocker = None
    archive_summary()
    store.snapshot('Running', rate, True)
    async with aiohttp.ClientSession(headers=headers, connector=connector, timeout=timeout) as session:
        while pending or (store.saved < store.target and store.queue and not stop.is_set()):
            while (not stop.is_set() and store.queue and
                   len(pending) < min(cfg['max_open_requests'], store.target - store.saved)):
                job_id, source = store.queue.popleft()
                store.reserve(job_id)
                store.active[job_id] = source
                pending[asyncio.create_task(request(store, session, job_id, rate, stop))] = job_id
            if not pending:
                break
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                job_id = pending.pop(task)
                source = store.active.pop(job_id)
                status, detail = task.result()
                if status in {'released','blocked'}:
                    store.queue.appendleft((job_id, source))
                if status == 'blocked':
                    blocker = detail
                    print(detail, flush=True)
                elif status == 'skipped':
                    store.failures.append(job_id)
                    print(f'Skipped article {job_id}: {detail}', flush=True)
            store.snapshot('Stopping' if stop.is_set() else 'Running', rate)
    state = 'Complete' if store.saved >= store.target else 'Paused' if stop.is_set() else 'Plan exhausted'
    store.snapshot(state, rate, True)
    if blocker:
        raise RuntimeError(blocker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Prepare and verify the article rotation offline')
    parser.add_argument('--replica-gpus', type=int, nargs='+',
                        help='Use the available local replicas selected by the dependent Qwen launch')
    parser.add_argument('--compare-group-widths', type=int, nargs=4, metavar='K',
                        help='Compare four Qwen replica group sizes on the live rotation')
    parser.add_argument('--stop-at', type=int, help='Stop a local smoke run at this absolute corpus count')
    args = parser.parse_args()
    config = json.loads((ROOT/'configs/config.json').read_text())
    run = config['run']
    if run['corpus_mode'] == 'local_qwen_articles':
        from qwen_articles import main as qwen_main
        return qwen_main(config, args)
    if args.stop_at is not None:
        parser.error('--stop-at is for local Qwen article runs')
    if run['corpus_mode'] != 'anthropic_articles' or run['target_sft_docs'] != 0:
        parser.error('Configure anthropic_articles and a dialogue target of zero')
    with ExitStack() as stack:
        for lock in (STORE/'.lock', OUT/'.lock', LOCAL/'.lock'):
            fcntl.flock(stack.enter_context(lock.open('a')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = stack.enter_context(closing(sqlite3.connect(STORE/'batch.sqlite3')))
        db.row_factory = sqlite3.Row
        export = stack.enter_context(EXPORT['article'].open('r+b'))
        store = Corpus(db, export, run)
        key = read_key_file(KEY_FILE, 'ANTHROPIC_API_KEY')
        if args.prepare_only:
            if store.queue:
                job_id, _ = next(iter(store.queue))
                row = json.loads(db.execute('SELECT data FROM jobs WHERE id=?', (job_id,)).fetchone()[0])
                assert payload(row, run)['output_config']['format']['schema'] == SCHEMA and row['system_prompt']
            print(f"Verified article-only route: {store.saved} saved, target {store.target}, "
                  f"{len(store.queue)} available, next sources {[s for _, s in list(store.queue)[:7]]}")
            return
        asyncio.run(generate(store, config, key))


if __name__ == '__main__':
    main()
