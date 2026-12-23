import orjson as j, hashlib, time, sys
from pathlib import Path
from collections import Counter
h=Path(__file__).resolve().parent
def docs(key):
 deadline=time.monotonic()+430
 src=h/(key+'-summary.json')
 if key=='update-20261223':
  i=0
  count=0
  while True:
   part=h/f'data/articles/{key}-{i:05}.jsonl'
   if not part.is_file():
    if src.exists():
     if not part.is_file():break
     continue
    if time.monotonic()>deadline:raise TimeoutError(key)
    time.sleep(1)
    continue
   with part.open('rb',buffering=4194304) as f:
    for line in f:
     yield j.loads(line)
     count+=1
   i+=1
   if i%12==0:print('verified new article files',i,'rows',count,flush=True)
  summary=j.loads(src.read_bytes())
  assert count==summary['count'] and i==len(summary['shards'])
  return
 while not src.exists():
  if time.monotonic()>deadline:raise TimeoutError(key)
  time.sleep(2)
 summary=j.loads(src.read_bytes())
 count=0
 for part in summary['shards']:
  n=0
  with (h/part['path']).open('rb',buffering=4194304) as f:
   for l in f:
    row=j.loads(l)
    n+=1
    yield row
  assert n==part['rows']
  count+=n
 assert count==summary['count']
cids={}
sources={}
ids=set()
fields=Counter()
for row in docs('sources'):
 cid=row['id']
 assert cid not in cids
 assert row['url'].startswith(('http://','https://'))
 comments=set(x['id'] for x in row['comments'])
 cids[cid]=(comments,row['source'],row['url'],len(row['body']))
 for a in row['aliases']:
  if a['version']==1:
   key=(a['source'],a['id'])
   assert key not in sources
   sources[key]=(cid,a['url'],len(a.get('body',row['body'])))
  fields['aliases']+=1
 fields['canonical']+=1
 fields['comments']+=len(row['comments'])
print('raw matched',fields,len(sources),flush=True)
assert len(cids)==238075 and len(sources)==53359 and fields['aliases']==295842
for name in sys.argv[1:]:
 stats=Counter()
 for x in docs(name):
  cid=x['source_id']
  cc,s,url,n=cids[cid]
  if x['run']=='original':
   ref,url,n=sources[x['source'],x['record_id']]
   assert cid==ref
  else:
   assert cid==x['record_id'] and s==x['source']
  assert x['source_url']==url
  if not url:stats['missing_urls']+=1
  assert not (set(x)&{'prompt','user_input','model_output','token_ids','tokens'})
  assert isinstance(x['text'],str) and x['text']
  assert x['id'] not in ids
  ids.add(x['id'])
  if x['body_span'] and not 0<=x['body_span'][0]<=x['body_span'][1]<=n:stats['span_mismatch']+=1
  if set(x['canonical_comment_ids'])-cc:stats['missing_comments']+=1
  stats['articles']+=1
 print(name,stats,'unique articles',len(ids),flush=True)
 fields[name]=dict(stats)
assert len(ids)==1299800+2892697
assert fields['comments']==2831258
assert all(set(fields[k])=={'articles'} for k in sys.argv[1:])
(h/'local-validation-20261223.json').write_bytes(j.dumps(dict(fields),option=j.OPT_INDENT_2))
