from pathlib import Path
import orjson as j,hashlib,os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
h=Path(__file__).resolve().parent
r1=Path('../data_collection/raw_data/scott_lesswrong.jsonl')
post_ids={r['id']:r['metadata'].get('lesswrong_post_id') for r in map(j.loads,r1.open('rb'))}
urls={};missing={};stats=Counter()
for v,s,oid,cid,u,k,cm in map(j.loads,(h/'links.jsonl').open('rb')):
 if v==2:urls[cid]=u
 if not u:
  assert v==1 and s=='scott_lesswrong'
  missing[oid]=cid
assert len(missing)==239
for oid,cid in missing.items():
 assert urls[cid].startswith('https://www.lesswrong.com/posts/')
 assert not post_ids[oid] or post_ids[oid] in urls[cid]
 stats['id' if post_ids[oid] else 'merge']+=1
print(stats)
def enrich(part):
 p=h/part['path']
 current=hashlib.sha256()
 prior=hashlib.sha256()
 temp=p.with_suffix('.fix')
 updated=0
 size=0
 with p.open('rb',buffering=4*1024*1024) as f,temp.open('wb',buffering=4*1024*1024) as w:
  for line in f:
   prior.update(line)
   if b'"url_kind":"unavailable"' in line:
    d=j.loads(line)
    if 'aliases' in d:
     for a in d['aliases']:
      if not a['url']:
       assert a['source']=='scott_lesswrong' and d['id']==missing[a['id']]
       a['url']=urls[d['id']]
       a['url_kind']='canonical'
       updated+=1
    else:
     assert d['source']=='scott_lesswrong' and d['source_id']==missing[d['record_id']]
     d['source_url']=urls[d['source_id']]
     d['url_kind']='canonical'
     updated+=1
    line=j.dumps(d,option=j.OPT_APPEND_NEWLINE)
    assert b'"url_kind":"unavailable"' not in line
   current.update(line)
   w.write(line)
   size+=len(line)
 assert prior.hexdigest()==part['sha256'] and updated
 return dict(part,bytes=size,sha256=current.hexdigest()),updated
changes=[]
for name,shards,expected in [('sources',list(range(8,20))+[24],239),('original',[0,2,3,4,5,36],3568)]:
 f=h/(name+'-summary.json')
 summary=j.loads(f.read_bytes())
 with ThreadPoolExecutor(max_workers=4) as ex:
  results=list(ex.map(enrich,[summary['shards'][i] for i in shards]))
 assert sum(r[1] for r in results)==expected
 for i,(item,n) in zip(shards,results):
  changes.append({'before':summary['shards'][i],'after':item})
  summary['shards'][i]=item
 (h/(name+'-revised.json')).write_bytes(j.dumps(summary,option=j.OPT_INDENT_2))
 print(name,expected,len(shards))
(h/'fix-commit.json').write_bytes(j.dumps(changes))
for entry in changes:
 p=h/entry['after']['path']
 p.with_suffix('.fix').replace(p)
for name in ('sources','original'):
 (h/(name+'-revised.json')).replace(h/(name+'-summary.json'))
with (h/'links.fixed').open('wb') as f:
 for r in map(j.loads,(h/'links.jsonl').open('rb')):
  if not r[4]:r[4],r[5]=urls[r[3]],'canonical'
  f.write(j.dumps(r,option=j.OPT_APPEND_NEWLINE))
(h/'links.fixed').replace(h/'links.jsonl')
