"""Build private JSONL shards from the sealed collection and a committed article prefix."""
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import ExitStack
import hashlib
import orjson as j
import os
import re
import sqlite3
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
COL=ROOT.parent/'data_collection'
V=COL/'corpus_v2/20261218-r2'
B=ROOT/'outputs/qwen4-v2-36'
D=ROOT/'outputs/qwen4-2x-continue'
H=ROOT/'outputs/hf-ratmodel-20261221'
READY = V1 = None  # Only the legacy source exporter needs the collection snapshot.
SIZE=256*1024*1024
COLLECTION={'scott_squid314':'https://squid314.livejournal.com/','unsong':'https://unsongbook.com/',
            'acx_guest':'https://www.astralcodexten.com/','scott_acx':'https://www.astralcodexten.com/',
            'scott_ssc':'https://slatestarcodex.com/'}
def insist(ok,reason):
    if not ok: raise RuntimeError(str(reason))

def put(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(j.dumps(data,option=j.OPT_INDENT_2))
    tmp.replace(path)

def lines(path):
    with path.open('rb') as f:
        for line in f:yield j.loads(line)

def checked(path):
    with path.open('rb') as f:
        actual=hashlib.file_digest(f,'sha256').hexdigest()
    expected=READY['sha256'][str(path.relative_to(V))] if path.is_relative_to(V) else V1[str(path.relative_to(COL))]['sha256']
    insist(expected==actual, f'Source checksum mismatch in {path.name}')

def link(source,meta):
    for name,kind in [('url','source'),('edition_url','edition')]:
        u=meta.get(name)
        if isinstance(u,str) and u.strip().startswith(('https://','http://')):
            return u.strip(),kind
    if source in COLLECTION:return COLLECTION[source],'collection'
    return None,'unavailable'

class Shards:
    def __init__(self,kind,run):
        self.base=H/'data'/kind
        self.base.mkdir(parents=True,exist_ok=True)
        self.run=run
        self.count=0
        self.parts=[]
        self.f=None
    def append(self,row):
        line=j.dumps(row,option=j.OPT_APPEND_NEWLINE)
        if self.f and self.f.tell()+len(line)>SIZE:self.close()
        if not self.f:
            self.path=self.base/f'{self.run}-{len(self.parts):05}.jsonl'
            self.f=self.path.with_suffix('.part').open('wb')
            self.digest=hashlib.sha256()
            self.n=0
        self.f.write(line)
        self.digest.update(line)
        self.n+=1
        self.count+=1
    def close(self):
        if not self.f:return
        size=self.f.tell()
        self.f.close()
        self.f=None
        part=dict(path=str(self.path.relative_to(H)),bytes=size,rows=self.n,sha256=self.digest.hexdigest())
        self.path.with_suffix('.part').replace(self.path)
        self.parts.append(part)
        print(self.run,len(self.parts),self.count,size,flush=True)
    def finish(self,**meta):
        self.close()
        put(H/(self.run+'-summary.json'),dict(count=self.count,shards=self.parts,**meta))

def raw():
    out=Shards('raw_data','sources')
    als=defaultdict(list)
    for name in ['aliases.jsonl','comment_map.jsonl']:checked(V/name)
    for row in lines(V/'aliases.jsonl'):
        als[row['canonical_id']].append(row)
    insist(len(als)==READY['records'],'document count')
    changes={}
    for row in lines(V/'comment_map.jsonl'):
        m={k:v for k,v in row['comments'].items() if k!=v}
        if m:changes[row['source'],row['id']]=m
    print('alias groups',len(als), 'comment remaps',len(changes),flush=True)
    counts=Counter()
    handles={}
    with ExitStack() as stack:
        index=stack.enter_context((H/'links.part').open('wb'))
        def original(a):
            s=a['source']
            p=(COL/'raw_data' if a['version']==1 else V/'inputs')/(s+'.jsonl')
            if p not in handles:
                checked(p)
                handles[p]=stack.enter_context(p.open('rb'))
            f=handles[p]
            f.seek(a['offset'])
            x=j.loads(f.read(a['bytes']))
            insist(x['id']==a['id'],('input mismatch',s))
            return x
        for p in sorted((V/'sources').glob('*.jsonl')):
            checked(p)
            for x in lines(p):
                cid,source=x['id'],x['source']
                insist(p.stem==source,source)
                mid=x['metadata']['anchor_id']
                url,kind=link(source,x['metadata'])
                aliases=[]
                for a in als.pop(cid):
                    y=original(a)
                    s,oid=a['source'],a['id']
                    u,k=link(s,y['metadata'])
                    if not u and url:
                        post=y['metadata'].get('lesswrong_post_id')
                        insist(not post or post in url, 'post ID mismatch')
                        u,k=url,'canonical'
                    alias=dict(source=s,id=oid,url=u,url_kind=k,version=a['version'],match=a['match'])
                    # Preserve differing text, comments and provenance under the contributing ID.
                    for key in ('title','body','comments'):
                        if y[key]!=x[key]:alias[key]=y[key]
                    if a['match']!='anchor':alias['metadata']=y['metadata']
                    cm=changes.get((s,oid),{})
                    if cm:alias['comment_id_map']=cm
                    aliases.append(alias)
                    counts['inputs']+=1
                    if a['version']==1:
                        index.write(j.dumps([1,s,oid,cid,u,k,cm],option=j.OPT_APPEND_NEWLINE))
                        counts['originals']+=1
                insist(len(aliases)==x['metadata']['aliases'],('alias count',source))
                insist(any(a['id']==mid and a['source']==source for a in aliases),'missing anchor')
                if not url or kind=='collection':
                    for a in aliases:
                        if a['url_kind'] in ('source','edition'):
                            url,kind=a['url'],'alternate'
                            break
                counts['comments']+=len(x['comments'])
                counts[kind]+=1
                out.append(dict(id=cid,source=source,record_id=mid,url=url,url_kind=kind,title=x['title'],
                                body=x['body'],comments=x['comments'],metadata=x['metadata'],aliases=aliases))
                index.write(j.dumps([2,source,cid,cid,url,kind,{}],option=j.OPT_APPEND_NEWLINE))
    insist(not als and out.count==READY['records'] and counts['inputs']==295842,counts)
    insist(counts['comments']==READY['counts']['comments'] and counts['originals']==READY['originals'],counts)
    (H/'links.part').replace(H/'links.jsonl')
    out.finish(counts=counts)
    print(counts)


def article(row,src,run):
    from batch_plan import identity
    cid,u,k,cm=src
    h=identity(row,'article')
    insist(row.get('uid',h)==h and row['kind']=='article' and row['text'].strip(),('article',row['rank']))
    comment_ids=row.get('comment_ids') or []
    return dict(id=h,source_id=cid,source=row['source'],record_id=row['record_id'],source_url=u,
                url_kind=k,comment_ids=comment_ids,canonical_comment_ids=[cm.get(t,t) for t in comment_ids],
                body_span=row.get('body_span'),generation_idx=row['generation_idx'],rank=row['rank'],
                run=run,model=row['model'],text=row['text'])


def articles(run,base=None):
    isold=run=='original'
    if isold:
        meta=j.loads((ROOT/'outputs/qwen4-articles-exhaust/final.json').read_bytes())
        path=ROOT/'outputs/corpus/pretrain.jsonl'
        boundary,expected=meta['size_bytes'],meta['saved_articles']
        stamp=meta['stopped_utc']
    else:
        path=B/'pretrain.jsonl'
        meta=j.loads((B/'status.json').read_bytes())
        boundary,expected=meta['export_bytes'],meta['saved']
        stamp=meta['time']
    links={(s,oid):(cid,u,k,cm) for v,s,oid,cid,u,k,cm in lines(H/'links.jsonl') if v==(1 if isold else 2)}
    saved=0
    start=0
    tokens=0
    if base:
        prev=j.loads((H/(base+'-summary.json')).read_bytes())
        start=prev['export_bytes']
        saved=prev['total_saved']
        tokens=prev['token_count']
    out=Shards('articles',run)
    seen=set()
    sha=hashlib.sha256()
    print('snapshot',stamp,boundary,expected,'prior',saved,flush=True)
    with ExitStack() as stack:
        if not isold:
            db=sqlite3.connect(f'file:{B}/ledger.sqlite?mode=ro',uri=True)
            stack.callback(db.close)
            # Materialize this finite offset range, closing the read transaction before encoding.
            accepted=db.execute('SELECT pos,size,line_sha,tokens FROM jobs LEFT JOIN outbox ON job=id WHERE job IS NULL AND pos>=? AND pos<? ORDER BY pos',(start,boundary)).fetchall()
            insist(len(accepted)==expected-saved,('uncommitted',len(accepted),expected-saved))
        f=stack.enter_context(path.open('rb',buffering=8*1024*1024))
        f.seek(start)
        pos=start
        while pos<boundary:
            line=f.readline()
            insist(line.endswith(b'\n') and pos+len(line)<=boundary,('invalid boundary',pos))
            if isold:sha.update(line)
            else:
                p,size,digest,n=accepted[out.count]
                insist(p==pos and size==len(line) and digest==hashlib.sha256(line).digest(),('line mismatch',pos))
                tokens+=n
            r=j.loads(line)
            doc=article(r,links[r['source'],r['record_id']], 'original' if isold else 'high-yield')
            insist(doc['id'] not in seen,'duplicate saved job')
            seen.add(doc['id'])
            out.append(doc)
            pos+=len(line)
        insist(pos==boundary and saved+out.count==expected,('row count',out.count,expected))
        if isold:
            insist(sha.hexdigest()==meta['sha256'] and f.read(1)==b'','original seal mismatch')
            tokens=2362498617
        else:insist(tokens==meta['tokens'],'new token total')
    out.finish(export_bytes=boundary,total_saved=expected,token_count=tokens,as_of=stamp)


if __name__=='__main__':
    os.umask(0o077)
    command=sys.argv[1]
    if command=='qwen4-2x-continue':
        import argparse
        from export_continuation import arguments, export
        export(arguments(argparse.ArgumentParser()).parse_args(sys.argv[2:]))
    elif command=='raw':
        READY=j.loads((V/'READY.json').read_bytes())
        V1=j.loads((COL/'manifests/v1.json').read_bytes())
        raw()
    elif command in ('original','high-yield'):articles(command)
    elif command.startswith('update-'):articles(command,sys.argv[2])
    else:raise ValueError(command)
