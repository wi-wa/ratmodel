"""Generate paired article and SFT examples across the finished per-source corpus."""
from contextlib import ExitStack, closing
from itertools import islice
import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import re
import ssl
import time

import aiohttp
from generate import ROOT, OpenRouter, extract, read_key

KINDS = ('article', 'dialogue')
OUT = ROOT/'outputs/corpus'
STORIES = {'hpmor','unsong','radiance','luminosity','flashes','project_lawful','metropolitan_man'}
AVOID = re.compile(r'bioweapon|biological weapons?|gain.of.function|engineer(?:ed|ing) pathogens?|synthesis screening|weaponiz|malware|privilege escalation|exploit development|firearm|assassinat|shooting technique|explosive device', re.I)

# Stories embedded in essay feeds that do not supply per-record genre metadata.
MIXED_SOURCE_FICTION = {
    'Idol Words', 'G.K. Chesterton On AI Risk', 'The Witching Hour', 'The Moral Of The Story',
    'A Story With Zombies', 'The Goddess of Everything Else', 'A Modern Myth', 'Transhumanist Fables',
    'The Logician And The God-Emperor', 'Universal Love, Said The Cactus Person', 'The GATTACA Trilogy',
    'The Study of Anglophysics', 'A Parable On Obsolete Ideologies', 'Being John Rawls',
    'What Is Man, That Thou Art Mindful Of Him?', 'The Gods Only Have Power Because We Believe In Them',
    'Lives Of The Rationalist Saints', 'It Was You Who Made My Blue Eyes Blue', 'Interview With The Frost Giant',
    'The Last Temptation of Christ', 'Hello very much. What color light blue shirt do you have?',
    'The Parable Of The Fallen Pendulum - Part 1', '∀: a story',
    'List Of Fictional Cryptocurrencies Banned By The SEC', "Riddle Of The Sphinx II: Sustained Release Riddlin'",
}


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'))+'\n')
    tmp.replace(path)


def discussion_chains(row):
    comments = {c['id']: c for c in row['comments']}
    for endpoint in sorted(comments, key=lambda k: digest('chain',row['id'],k)):
        ident = endpoint
        seen = set()
        chain = []
        while ident is not None and ident in comments and ident not in seen:
            seen.add(ident)
            c = comments[ident]
            if not c['body'].strip() or c['body'].strip() in ('[deleted]', '[removed]'):
                break
            chain.append(c)
            ident = c.get('parent_id')
        if ident is None and chain and sum(len(c['body']) for c in chain)<=32000:
            yield list(reversed(chain))


def category(source, row):
    title = row['title']
    url = row['metadata'].get('url','')
    if source=='alicorn':
        if '/radiance/' in url: return 'radiance'
        if '/flashes/' in url: return 'flashes'
        return 'luminosity'
    if source in STORIES: return source
    if title in MIXED_SOURCE_FICTION or 'Bay Area House Party' in title:
        return 'fiction'
    if re.search(r'\b(?:repost of a story which I wrote|this is a short story)\b', row['body'][:200], re.I):
        return 'fiction'
    if '/fiction/' in url or re.search(r'^\s*\[(?:fiction|short story)\]|\(fiction\)\s*$',title,re.I):
        return 'fiction'
    return 'nonfiction'


def dialogue_turn_bounds(record):
    return (16, 16) if record['category'] == 'nonfiction' else (16, 24)


def eligible_records(path, templates, contexts, kinds, chain_index=0):
    with path.open('rb') as f:
        yield from eligible_stream(f, path.stem, templates, contexts, kinds, chain_index)


def eligible_stream(f, source, templates, contexts, kinds, chain_index=0):
    """Read the same selector from a seekable JSONL file or a public snapshot in memory."""
    candidates = []
    while True:
        offset = f.tell()
        line = f.readline()
        if not line: break
        row = json.loads(line)
        candidates.append((digest('paired-corpus-v1',source,row['id']),offset))
    rank = 0
    seen = set()
    for _,offset in sorted(candidates):
        f.seek(offset)
        row = json.loads(f.readline())
        if row['id'] in seen:
            continue
        title, body = row['title'],row['body']
        family = category(source,row)
        fiction = family!='nonfiction'
        if re.search(r"nuclear weapons|incident investigation report|cyber special operations|biology RCT|medication megadoses|progesterone megadoses|SHADE-Arena|criminal scam operation",title,re.I): continue
        if re.search(r'working exploits|smart contract exploits|attempted exploits|how would you take over Rome|atomic bomb considered as|universal jailbreaks|many-shot jailbreaking', title, re.I): continue
        if title in {"AI Impacts Wiki","Another (outer) alignment failure story"} or title.isdigit(): continue
        if len(body.strip())<500 or row['metadata'].get('deleted') or row['metadata'].get('retracted'): continue
        if fiction and (len(body)<1200 or re.match(r"^(?:preface|author[’']?s|postscript|table of contents|copyright|front matter|acknowledg)",title,re.I)): continue
        if source=='unsong' and row['metadata'].get('kind')=='companion': continue
        if re.search(r'^(?:references|bibliography|cover|contents|title page)$',title,re.I): continue
        limit = 24000 if fiction else 74000
        end = len(body)
        if end>limit:
            # Keep the opening coherent, stopping at a paragraph or sentence when possible.
            end = max(body.rfind('\n\n',limit*3//4,limit),body.rfind('. ',limit*3//4,limit))
            if end<0: end=body.rfind(' ',limit*3//4,limit)
            end = limit if end<0 else end+1
        if chain_index and not row['comments']:
            continue
        chain = next(islice(discussion_chains(row), chain_index, None), [])
        if row['comments'] and not chain: continue
        user = {'title':title,'body':body[:end]}
        if end<len(body): user['excerpt']=True
        if chain: user['comments']=[c['body'] for c in chain]
        user_text = json.dumps(user,ensure_ascii=False,indent=2)
        if AVOID.search(user_text): continue
        prompts = {}
        for kind in kinds:
            template = templates[('fiction_' if fiction else '')+kind]
            if fiction:
                context = contexts[family]
                if isinstance(context, dict):
                    context = context[kind]
                template = template.replace('{context}', context)
            prompts[kind] = template
        rank += 1
        seen.add(row['id'])
        yield dict(source=source,rank=rank,record_id=row['id'],title=title,
                          post_idx=row['metadata'].get('post_idx'),comment_idx=chain[-1].get('comment_idx') if chain else None,
                          comment_ids=[c['id'] for c in chain],generation_idx=1,category=family,
                          body_span=[0,end],raw_body_chars=len(body),user_input=user_text,system_prompts=prompts)


def record_visits(path, weight, templates, contexts, kinds):
    """Make one complete pass through this source for each permitted generation."""
    for generation in range(1, weight + 1):
        with closing(eligible_records(path, templates, contexts, kinds)) as records:
            for record in records:
                record['generation_idx'] = generation
                yield record


def round_robin_sources(paths, visits_for_source, after=''):
    """Each active source contributes exactly one visit per round."""
    order = sorted(paths, key=lambda p: (p.stem <= after, p.stem))
    with ExitStack() as stack:
        streams = [stack.enter_context(closing(visits_for_source(p))) for p in order]
        while streams:
            next_round = []
            for stream in streams:
                visit = next(stream, None)
                if visit is not None:
                    next_round.append(stream)
                    yield visit
            streams = next_round


def make_plan(config):
    templates = {p.stem:p.read_text() for p in (ROOT/'prompts').glob('*.txt')}
    contexts = json.loads((ROOT/'prompts/story_contexts.json').read_text())
    files = sorted((ROOT / 'raw_data').glob('*.jsonl'))
    settings = config['run']
    if settings.get('corpus_mode') != 'dialogue_only':
        target = settings['corpus_pairs_per_source']
        plan = []
        for path in files:
            with closing(eligible_records(path, templates, contexts, KINDS)) as records:
                picks = list(islice(records, target))
            if len(picks) != target:
                raise ValueError(f'{path.stem} has only {len(picks)} eligible records')
            plan.extend(picks)
        return plan

    weights = settings.get('dialogue_source_weights', {})
    if weights.keys() - {p.stem for p in files} or any(type(w) is not int or w < 1 for w in weights.values()):
        raise ValueError('Source weights must be positive integers for known sources')
    target = settings['target_sft_docs']
    if type(target) is not int or target < 1:
        raise ValueError('target_sft_docs must be a positive integer')
    def visits(path):
        return record_visits(path, weights.get(path.stem, 1), templates, contexts, ('dialogue',))

    with closing(round_robin_sources(files, visits)) as records:
        plan = list(islice(records, target))
    if len(plan) < target:
        raise ValueError(f'Eligible records and weights provide only {len(plan)} of {target} dialogues')
    for row in plan:
        # Keep the historical sample path for a given record and generation.
        row['rank'] = (row['rank'] - 1) * weights.get(row['source'], 1) + row['generation_idx']
    return plan


class Run:
    def __init__(self,plan,settings):
        self.plan=plan
        self.model=settings['model']
        self.settings=settings
        self.kinds = ('dialogue',) if settings.get('corpus_mode') == 'dialogue_only' else KINDS
        overrides = OUT / "story_dialogue_models.json"
        self.story_models = json.loads(overrides.read_text()) if overrides.exists() else {}
        batch_file = OUT / "batch_route.json"
        self.batch_route = json.loads(batch_file.read_text()) if batch_file.exists() else {}
        self.batch_records = {source: set(ids) for source, ids in self.batch_route.get('records', {}).items()}
        self.sources={}
        self.missing=[]
        self.failed=[]
        for p in plan:
            source=p['source']
            group=self.sources.setdefault(source,{'target':0,'article':{},'dialogue':{}})
            group['target']+=1
            for k in self.kinds:
                dest=self.path(p,k)
                if dest.exists():
                    r=json.loads(dest.read_text())
                    if r['generation_idx'] != p['generation_idx'] or r['kind'] != k:
                        raise ValueError(f'Saved generation identity differs at {dest}')
                    model, pin, effort = self.route(p, k)
                    if pin and r.get('provider', '').lower().replace(' ', '-') != pin:
                        raise ValueError(f'Saved provider differs at {dest}')
                    if (r['record_id'],r['user_input'],r['system_prompt'],r['model'])!=(p['record_id'],p['user_input'],p['system_prompts'][k],model):
                        raise ValueError(f'Saved input differs at {dest}; use a separate output directory for a new experiment')
                    # Samples predating per-kind reasoning were generated with low effort.
                    if r.get('effort_level', 'low') != effort:
                        raise ValueError(f'Saved reasoning effort differs at {dest}')
                    self.add(p,k,r)
                else:
                    self.missing.append((p,k))

        self.models = list(dict.fromkeys(self.route(p, k)[0] for p in plan for k in self.kinds))

    def route(self, record, kind):
        if record['record_id'] in self.batch_records.get(record['source'], ()):
            return self.batch_route['model'], self.batch_route.get('provider'), self.batch_route['effort_level']
        if kind == 'dialogue' and record['category'] != 'nonfiction':
            default = self.settings.get('fiction_dialogue_model', 'anthropic/claude-sonnet-5.5')
            model = self.story_models.get(record['source'], {}).get(record['record_id'], default)
            return (model,
                    self.settings.get('fiction_dialogue_provider', 'anthropic'),
                    self.settings.get('fiction_dialogue_effort_level', 'high'))
        if kind == 'dialogue' and 'nonfiction_dialogue_model' in self.settings:
            return (self.settings['nonfiction_dialogue_model'], self.settings['nonfiction_dialogue_provider'],
                    self.settings['nonfiction_dialogue_effort_level'])
        return self.model, None, self.settings['effort_level']

    @staticmethod
    def path(p,k):
        return OUT/'samples'/p['source']/k/(str(p['rank'])+'.json')

    def add(self,p,k,r):
        parsed=extract(k,r['model_output'],dialogue_turn_bounds(p))
        length=len(parsed['text']) if k=='article' else sum(len(t['content']) for t in parsed['messages'])
        self.sources[p['source']][k][p['rank']]=length

    def snapshot(self,state):
        save(OUT/'summary.json',dict(state=state,kinds=self.kinds,model=' · '.join(self.models),updated=int(time.time()),sources=self.sources,failed=self.failed))

    async def one(self,router,p,k):
        try:
            model, pin, effort = self.route(p, k)
            result = await router.request(k, p['user_input'], system_prompt=p['system_prompts'][k],
                                          include_content=True, turn_bounds=dialogue_turn_bounds(p), effort_level=effort,
                                          model=model, provider_pin=pin)
            if result is None: raise ValueError('Invalid structured output')
            parsed, content, provider, response_model = result
            if self.kinds == ('dialogue',) and response_model != model:
                raise ValueError(f'Unexpected response model {response_model!r} for {model!r}')
            row={key:value for key,value in p.items() if key!='system_prompts'}
            row.update(kind=k,model=model,provider=provider,response_model=response_model,effort_level=effort,system_prompt=p['system_prompts'][k],model_output=content,**parsed)
            save(self.path(p,k),row)
            self.add(p,k,row)
        except Exception as e:
            self.failed.append([p['source'],p['rank'],k])
            print(f"{p['source']} {p['rank']} {k}: {type(e).__name__}: {e}",flush=True)
        self.snapshot('Running')

    def export(self):
        for kind,name in [('article','pretrain'),('dialogue','sft')]:
            if kind not in self.kinds:
                continue
            path=OUT/(name+'.jsonl');tmp=path.with_suffix('.tmp')
            with tmp.open('w') as f:
                for p in self.plan:
                    sample=self.path(p,kind)
                    if sample.exists(): f.write(sample.read_text())
            # The export is rebuilt from the sample files. Where those were deleted (outputs/corpus/samples on
            # birget, 24 December 2026) the rebuild comes out shorter: keep the existing export in that case.
            if path.exists() and tmp.stat().st_size < path.stat().st_size:
                tmp.unlink()
                raise RuntimeError(f'{path} is longer than its rebuild from the sample files; it was left unchanged')
            tmp.replace(path)


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/config.json').read_text())
    if config['run'].get('corpus_mode') in ('anthropic_articles', 'local_qwen_articles'):
        parser.exit(message='Article-only generation uses scripts/generate_articles.py.\n')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=make_plan(config)
        run=Run(plan,config['run'])
        plan_path = OUT / 'plan.json'
        with plan_path.with_suffix('.tmp').open('w') as f:
            json.dump(plan, f, ensure_ascii=False, separators=(',', ':'))
        plan_path.with_suffix('.tmp').replace(plan_path)
        run.snapshot('Prepared')
        if args.prepare_only: return
        run.snapshot('Running')
        try:
            if run.missing:
                timeout=aiohttp.ClientTimeout(total=config['knobs']['request_timeout'],ceil_threshold=float('inf'))
                tls=ssl.create_default_context()
                # The standalone Python on birget does not discover Rocky Linux's system CA bundle.
                system_ca=Path('/etc/pki/tls/certs/ca-bundle.crt')
                if not tls.get_ca_certs() and system_ca.is_file():
                    tls.load_verify_locations(cafile=str(system_ca))
                connector=aiohttp.TCPConnector(ssl=tls)
                async with aiohttp.ClientSession(headers={'Authorization':'Bearer '+read_key()},timeout=timeout,connector=connector) as session:
                    router=OpenRouter(session,config,{})
                    # Queue pairs round-robin across sources and keep at most the configured number in flight.
                    queue = run.missing.copy()
                    if len(run.kinds) == 2:
                        queue.sort(key=lambda job: (job[0]['rank'], job[0]['source'], job[1]))
                    # Verify one request per route before dispatching a fresh batch.
                    if len(queue) == len(run.kinds) * len(plan):
                        probes = {}
                        for p, k in queue:
                            probes.setdefault(run.route(p, k), (p, k))
                        for job in probes.values():
                            queue.remove(job)
                            await run.one(router, *job)
                            if run.failed:
                                raise RuntimeError('Initial request failed; consult provider response before sending the batch')

                    async def dispatch(queue):
                        jobs = iter(queue)
                        async def worker():
                            for p, k in jobs:
                                await run.one(router, p, k)
                        async with asyncio.TaskGroup() as tasks:
                            for _ in range(min(len(queue), config['knobs']['max_open_requests'])):
                                tasks.create_task(worker())

                    await dispatch(queue)
                    # Revisit isolated failures after the healthy requests have finished.
                    if 0 < len(run.failed) < len(queue):
                        failed_keys = {tuple(key) for key in run.failed}
                        retry = [(p, k) for p, k in queue if (p['source'], p['rank'], k) in failed_keys]
                        run.failed.clear()
                        await dispatch(retry)
            if run.failed: raise RuntimeError(f'{len(run.failed)} outputs need retry')
        except BaseException:
            run.snapshot('Stopped')
            raise
        finally:
            run.export()
        run.snapshot('Complete')


if __name__=='__main__':
    if json.loads((ROOT/'configs/config.json').read_text())['run'].get('corpus_mode') == 'batch':
        from generate_batches import main as batch_main
        batch_main()
    else:
        asyncio.run(main())
