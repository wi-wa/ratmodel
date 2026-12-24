"""Export the archived dialogues as Hugging Face JSONL shards (data/dialogues).

Input: the sealed dialogue export of the original generation run, outputs/corpus/sft.jsonl
(one dialogue per line, written from the V1 source collection between 30 Nov and 1 Dec 2026).

Each dialogue is linked to its canonical source record the same way export_hf_ratmodel.py links the
original articles (links.jsonl, version 1), so rows join to data/raw_data on `source_id`.
Row fields follow data/articles with `messages` in place of `text`; `category` and `token_count`
are added. Prompts, raw model output and provider fields are left out.

  build     write <out>/data/dialogues/dialogues-NNNNN.jsonl and <out>/dialogues-summary.json
  validate  re-read the written shards against the published raw_data shards, recount tokens,
            and write <out>/validation.json

Token counts use the Mix v3 32K tokenizer with encode_ordinary on each message's content, summed
over the dialogue. They exclude role markers, turn separators and document boundary tokens.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import orjson as j

TOKENIZER_SHA = '1077325f6221991895e703418dbc0787a7fb5488a6623807830e588ee4aa10cc'
SIZE = 256 * 1024 * 1024
RUN = 'dialogues'
FIELDS = ('id', 'source_id', 'source', 'record_id', 'source_url', 'url_kind', 'comment_ids',
          'canonical_comment_ids', 'body_span', 'generation_idx', 'rank', 'run', 'category', 'model',
          'token_count', 'messages')
# Account names and other private strings that must not appear in a published row. They are private themselves,
# so they are read from the environment, with "|" between them, and not kept in the repository.
PRIVATE_NAMES = [re.escape(n).encode() for n in os.environ.get('RATMODEL_PRIVATE_NAMES', '').split('|') if n]
# Same credential screen as the trace export (outputs/hf-ratmodel-traces-20261223/build.py).
SCREEN = {
    'hub': rb'\bhf_[a-zA-Z0-9]{28,}',
    'openai': rb'\bsk-(?:(?:proj|svcacct|ant-api[0-9]+|or-v1)-)?[a-zA-Z0-9_-]{34,}',
    'github': rb'\b(?:gh[pours]_[a-zA-Z0-9]{31,}|github_pat_[A-Za-z0-9_]{35,})',
    'cloud': rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9_-]{24,}|sk_live_[a-zA-Z0-9]{20,}',
    'private_key': rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
    'auth': rb'(?i:bearer) [0-9a-zA-Z_.~+/=-]{32,}|eyJ[a-zA-Z0-9_-]{12,}\.eyJ[a-zA-Z0-9_.-]{28,}',
    'credential_url': rb'https?://[A-Za-z0-9_.-]{2,48}:[A-Za-z0-9._-]{15,90}@',
    'local': b'(?i:' + b'|'.join(PRIVATE_NAMES + [rb'birget\.uib\.no', rb'/cluster/work/projects/nn[0-9]+k',
                                                 rb'/root/agents/projects/ratmodel']) + b')',
    'config': rb'''(?i:(?:api[-_]?key|api[-_]?secret|secret[_-]?access[_-]?key|auth[_-]?token|access[_-]?token|client[_-]?secret|private[_-]?key|password)(?:\\*["'])?\s*[:=]\s*(?:\\*["'])?)[A-Za-z0-9./+_=-]{22,}''',
    'url_access': rb'(?i:[?&](?:x-amz-signature|x-goog-signature|signature|access_token|auth_token|api_key|apikey|client_secret|token)=)[a-zA-Z0-9%+/=_~.-]{24,}',
    'keybody': rb'\b(?:MII[EJCFI][A-Za-z0-9+/]{4,}B[A-Za-z0-9+/]*[A-Za-z0-9+/]{26,}|b3BlbnNzaC1rZXktdjEAAAA[A-Za-z0-9+/]{25,})',
    'stores': rb'(?:mongodb(?:\+srv)?|redis|mysql|postgres(?:ql)?)://[^:/\s\\"@]{1,40}:[^@/\s\\"<>]{8,80}@',
    'vendor': rb'\b(?:glpat-[A-Za-z0-9_-]{20,}|dapi[a-z0-9]{32}|npm_[A-Za-z0-9]{36}|SG\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{35,}|ya29\.[A-Za-z0-9._-]{30,}|AKIA[A-Z0-9]{16})',
}
HEAD = re.compile(rb'\{"id":"([^"\\]+)"')


def insist(ok, reason):
    if not ok:
        raise RuntimeError(str(reason))


def put(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(j.dumps(data, option=j.OPT_INDENT_2))
    tmp.replace(path)


def lines(path):
    with open(path, 'rb', buffering=4 << 20) as f:
        for line in f:
            yield j.loads(line)


def digest(*parts):
    """generate_corpus.digest: the id of one generation job."""
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


# ------------------------------------------------------------------------------------------ workers
ENC = None
NEWLINE = None
NEEDED = frozenset()
PATTERNS = None


def start(tokenizer, needed=()):
    global ENC, NEWLINE, NEEDED, PATTERNS
    import tiktoken
    insist('RATMODEL_PRIVATE_NAMES' in os.environ, 'set RATMODEL_PRIVATE_NAMES: the private names to screen for, "|" between them (it may be empty)')
    raw = Path(tokenizer).read_bytes()
    insist(hashlib.sha256(raw).hexdigest() == TOKENIZER_SHA, 'tokenizer checksum')
    spec = json.loads(raw)
    ENC = tiktoken.Encoding(name='ratmodel32k', pat_str=spec['pattern'],
                            mergeable_ranks={base64.b64decode(t): r for r, t in enumerate(spec['tokens'])},
                            special_tokens={**dict(spec['special']), '<|endoftext|>': spec['eos']})
    NEWLINE = len(ENC.encode_ordinary('\n'))
    NEEDED = frozenset(needed)
    PATTERNS = {k: re.compile(v, re.ASCII) for k, v in SCREEN.items()}


def count(batch):
    """Per dialogue: content tokens, tokens under the 9 Dec chat template, and credential-screen hits."""
    out = []
    for messages in batch:
        turns = [len(ENC.encode_ordinary(m['content'])) for m in messages]
        content = sum(turns)
        # mix3_build.render: <bos>, then per turn a role token, the content and <end_of_turn>,
        # one "\n" between turns, then <eos>. These dialogues carry no reasoning.
        chat = 1 + content + 2 * len(turns) + NEWLINE * (len(turns) - 1) + 1
        hits = Counter()
        for m in messages:
            data = m['content'].encode()
            for name, pattern in PATTERNS.items():
                if pattern.search(data):
                    hits[name] += 1
        out.append((content, chat, dict(hits)))
    return out


def raw_shard(path):
    """Index the canonical records the dialogues point at, from one published raw_data shard."""
    out = {}
    rows = 0
    with open(path, 'rb', buffering=4 << 20) as f:
        for line in f:
            rows += 1
            head = HEAD.match(line)
            insist(head, ('raw row prefix', path))
            if head.group(1).decode() not in NEEDED:
                continue
            x = j.loads(line)
            meta = x['metadata']
            v1 = [(a['source'], a['id'], a['url'], len(a.get('body', x['body'])))
                  for a in x['aliases'] if a['version'] == 1]
            out[x['id']] = dict(source=x['source'], url=x['url'], comments=[c['id'] for c in x['comments']],
                                held_out=bool(meta.get('held_out')), priority=meta.get('priority'),
                                quality=meta.get('quality'), v1=v1)
    return rows, out


# ------------------------------------------------------------------------------------------- shards
class Shards:
    def __init__(self, out):
        self.root = out
        self.base = out / 'data' / RUN
        self.base.mkdir(parents=True, exist_ok=True)
        self.count = 0
        self.parts = []
        self.f = None

    def append(self, row):
        line = j.dumps(row, option=j.OPT_APPEND_NEWLINE)
        if self.f and self.f.tell() + len(line) > SIZE:
            self.close()
        if not self.f:
            self.path = self.base / f'{RUN}-{len(self.parts):05}.jsonl'
            self.f = self.path.with_suffix('.part').open('wb')
            self.digest = hashlib.sha256()
            self.n = 0
        self.f.write(line)
        self.digest.update(line)
        self.n += 1
        self.count += 1

    def close(self):
        if not self.f:
            return
        size = self.f.tell()
        self.f.close()
        self.f = None
        self.path.with_suffix('.part').replace(self.path)
        self.parts.append(dict(path=str(self.path.relative_to(self.root)), bytes=size, rows=self.n,
                               sha256=self.digest.hexdigest()))
        print(RUN, len(self.parts), self.count, size, flush=True)


def raw_index(args, needed):
    paths = sorted((args.release / 'data/raw_data').glob('sources-*.jsonl'))
    insist(len(paths) == 29, ('raw shard count', len(paths)))
    index = {}
    rows = 0
    with Pool(args.workers, start, (args.tokenizer, needed)) as pool:
        for n, part in pool.imap_unordered(raw_shard, paths):
            rows += n
            index.update(part)
    insist(rows == 238075, ('raw rows', rows))
    insist(len(index) == len(needed), ('raw records found', len(index), len(needed)))
    return index


def batches(items, size=64):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# -------------------------------------------------------------------------------------------- build
def build(args):
    src = args.root / 'outputs/corpus/sft.jsonl'
    links = {(s, oid): (cid, u, k, cm) for v, s, oid, cid, u, k, cm in lines(args.release / 'links.jsonl') if v == 1}
    insist(len(links) == 53359, ('V1 links', len(links)))
    rows = []
    odd = Counter()
    seen = set()
    sha = hashlib.sha256()
    size = 0
    with open(src, 'rb', buffering=8 << 20) as f:
        for line in f:
            insist(line.endswith(b'\n'), 'unterminated input row')
            sha.update(line)
            size += len(line)
            r = j.loads(line)
            insist(r['kind'] == 'dialogue', ('kind', r['kind']))
            cid, u, k, cm = links[r['source'], r['record_id']]
            comment_ids = r.get('comment_ids') or []
            h = digest(r['source'], r['record_id'], r['comment_ids'], 'dialogue', r['generation_idx'])
            insist(r.get('uid', h) == h and h not in seen, ('dialogue id', r['source'], r['rank']))
            seen.add(h)
            messages = []
            for i, m in enumerate(r['messages']):
                insist(set(m) == {'role', 'content'}, ('message fields', sorted(m)))
                insist(m['role'] == ('user', 'assistant')[i % 2], ('turn order', r['source'], r['rank'], i))
                insist(isinstance(m['content'], str) and m['content'].strip(), ('empty turn', r['source'], r['rank'], i))
                messages.append(dict(role=m['role'], content=m['content']))
            insist(len(messages) >= 2, ('short dialogue', r['source'], r['rank']))
            if len(messages) % 2:
                odd['ends on a user turn'] += 1
            rows.append(dict(id=h, source_id=cid, source=r['source'], record_id=r['record_id'], source_url=u,
                             url_kind=k, comment_ids=comment_ids,
                             canonical_comment_ids=[cm.get(t, t) for t in comment_ids],
                             body_span=r.get('body_span'), generation_idx=r['generation_idx'], rank=r['rank'],
                             run='original', category=r['category'], model=r['model'], token_count=None,
                             messages=messages))
    print('read', len(rows), 'dialogues,', size, 'bytes', flush=True)
    index = raw_index(args, {r['source_id'] for r in rows})
    with Pool(args.workers, start, (args.tokenizer,)) as pool:
        counted = [x for part in pool.imap(count, batches([r['messages'] for r in rows])) for x in part]
    insist(len(counted) == len(rows), 'token rows')
    out = Shards(args.out)
    tally = Counter()
    groups = {name: Counter() for name in ('source', 'model', 'category', 'priority', 'quality', 'url_kind')}
    tokens = {name: Counter() for name in groups}
    screen = Counter()
    flagged = []
    held = set()
    for r, (content, chat, hits) in zip(rows, counted):
        r['token_count'] = content
        insist(tuple(r) == FIELDS, 'field order')
        raw = index[r['source_id']]
        keys = dict(source=r['source'], model=r['model'], category=r['category'], priority=raw['priority'],
                    quality=raw['quality'], url_kind=r['url_kind'])
        for name, key in keys.items():
            groups[name][str(key)] += 1
            tokens[name][str(key)] += content
        tally['tokens'] += content
        tally['chat_template_tokens'] += chat
        tally['turns'] += len(r['messages'])
        tally['characters'] += sum(len(m['content']) for m in r['messages'])
        if raw['held_out']:
            tally['held_out_dialogues'] += 1
            tally['held_out_tokens'] += content
            held.add(r['source_id'])
        if hits:
            screen.update(hits)
            flagged.append(dict(id=r['id'], hits=hits))
        out.append(r)
    out.close()
    insist(out.count == len(rows), 'row count')
    summary = dict(
        count=out.count, shards=out.parts, token_count=tally['tokens'], tokenizer_sha256=TOKENIZER_SHA,
        method='Mix v3 32K encode_ordinary on each message content, summed. Excludes role markers, turn '
               'separators and boundary tokens.',
        chat_template_tokens=tally['chat_template_tokens'],
        chat_template='mix3_build.render as of 9 Dec 2026: <bos>, per turn a role token + content + '
                      '<end_of_turn>, one newline between turns, <eos>',
        turns=tally['turns'], characters=tally['characters'],
        source_records=len(index), odd=dict(odd),
        held_out=dict(dialogues=tally['held_out_dialogues'], source_records=len(held),
                      tokens=tally['held_out_tokens']),
        by={name: {k: dict(dialogues=groups[name][k], tokens=tokens[name][k]) for k in sorted(groups[name])}
            for name in groups},
        screen=dict(patterns=dict(screen), rows=flagged),
        input=dict(path='outputs/corpus/sft.jsonl', bytes=size, rows=len(rows), sha256=sha.hexdigest()),
        as_of=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    put(args.out / (RUN + '-summary.json'), summary)
    print(j.dumps({k: v for k, v in summary.items() if k not in ('by', 'shards', 'screen')}, option=j.OPT_INDENT_2).decode())
    print('screen', dict(screen), 'rows flagged', len(flagged))


# ----------------------------------------------------------------------------------------- validate
def validate(args):
    summary = j.loads((args.out / (RUN + '-summary.json')).read_bytes())
    rows = []
    for part in summary['shards']:
        p = args.out / part['path']
        insist(p.stat().st_size == part['bytes'] and file_sha(p) == part['sha256'], ('shard changed', part['path']))
        n = 0
        for row in lines(p):
            n += 1
            rows.append(row)
        insist(n == part['rows'], ('shard rows', part['path']))
    insist(len(rows) == summary['count'], 'row count')
    index = raw_index(args, {r['source_id'] for r in rows})
    sources = {(s, oid): (cid, url, n) for cid, raw in index.items() for s, oid, url, n in raw['v1']}
    stats = Counter()
    ids = set()
    for x in rows:
        insist(tuple(x) == FIELDS, ('fields', sorted(x)))
        raw = index[x['source_id']]
        ref, url, n = sources[x['source'], x['record_id']]
        insist(ref == x['source_id'] and x['run'] == 'original', ('link', x['id']))
        insist(x['source_url'] == url and url.startswith(('http://', 'https://')), ('url', x['id']))
        insist(x['id'] not in ids and re.fullmatch('[0-9a-f]{64}', x['id']), ('id', x['id']))
        ids.add(x['id'])
        insist(x['id'] == digest(x['source'], x['record_id'], x['comment_ids'], 'dialogue', x['generation_idx']), 'digest')
        if x['body_span'] and not 0 <= x['body_span'][0] <= x['body_span'][1] <= n:
            stats['span_mismatch'] += 1
        if set(x['canonical_comment_ids']) - set(raw['comments']):
            stats['missing_comments'] += 1
        insist(len(x['canonical_comment_ids']) == len(x['comment_ids']), 'comment id lists')
        insist(isinstance(x['messages'], list) and len(x['messages']) >= 2, 'messages')
        for i, m in enumerate(x['messages']):
            insist(tuple(m) == ('role', 'content') and m['role'] == ('user', 'assistant')[i % 2], 'turn')
            insist(isinstance(m['content'], str) and m['content'].strip(), 'content')
        stats['dialogues'] += 1
        stats['held_out'] += raw['held_out']
    with Pool(args.workers, start, (args.tokenizer,)) as pool:
        counted = [x for part in pool.imap(count, batches([r['messages'] for r in rows])) for x in part]
    insist(all(r['token_count'] == c[0] for r, c in zip(rows, counted)), 'per-row token counts')
    stats['tokens'] = sum(c[0] for c in counted)
    insist(stats['tokens'] == summary['token_count'], 'token total')
    insist(stats['held_out'] == summary['held_out']['dialogues'], 'held-out count')
    insist(set(stats) <= {'dialogues', 'held_out', 'tokens'}, dict(stats))
    report = dict(stats, files=len(summary['shards']), bytes=sum(p['bytes'] for p in summary['shards']),
                  unique_ids=len(ids), source_records=len(index), tokenizer_sha256=TOKENIZER_SHA)
    put(args.out / 'validation.json', report)
    print(report)


if __name__ == '__main__':
    os.umask(0o077)
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('build', 'validate'))
    ap.add_argument('--root', type=Path, default=here, help='the article generation folder (holds outputs/)')
    ap.add_argument('--release', type=Path, help='folder with links.jsonl and data/raw_data (default: <root>/outputs/hf-ratmodel-20261221)')
    ap.add_argument('--out', type=Path, help='release folder to write (default: <root>/outputs/hf-ratmodel-dialogues-20261223)')
    ap.add_argument('--tokenizer', type=Path, help='Mix v3 32K tokenizer.json (default: <root>/../train/data/mix_v3_t8192/tokenizer.json)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    args.release = args.release or args.root / 'outputs/hf-ratmodel-20261221'
    args.out = args.out or args.root / 'outputs/hf-ratmodel-dialogues-20261223'
    args.tokenizer = args.tokenizer or args.root.parent / 'train/data/mix_v3_t8192/tokenizer.json'
    {'build': build, 'validate': validate}[args.command](args)
