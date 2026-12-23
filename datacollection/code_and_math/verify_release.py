from candidates import *
from screen import scan
from proof import assess
from collections import Counter
BASE=Path('release')
def readexport(k):
 p=Path('logs',k+'-export.json')
 while not p.exists():time.sleep(1)
 return j.loads(p.read_bytes())
def verify(task):
 k,s=task
 p=BASE/s['path']; ds=sources[k];h=hashlib.sha256()
 assert p.stat().st_size==s['bytes']
 seen={};total=0;low=10000;high=-123;tokens=Counter();ratings=Counter();votes=Counter();ids=set()
 with p.open('rb',buffering=4<<20) as fp:
  for i,line in enumerate(fp,1):
   h.update(line);d=j.loads(line)
   t=d['text'];n=len(enc.encode_ordinary(t))
   assert line[-1:]==b'\n' and 112<=n<=32768 and n==d['token_count'] and d['source']==ds and d['source_row']>=0
   key=fingerprint(t);assert key not in seen and d['id'] not in ids;seen[key]=d['id'];ids.add(d['id'])
   if k=='proof':
    kind,rank,metric=assess(t,d['metadata'])
    assert d['quality_signals']==metric and d['subset']==kind and d['selection_rank']==rank
    if kind=='stack_exchange':votes[str(d['score'])]+=1
    assert d['source_file'].startswith('train/')
    tokens[kind]+=n
   else:
    rank=d['score'];assert d['int_score']>=4
    ratings[str(d['int_score'])]+=n
    if k=='stack':
     assert d['license_type']=='permissive' and d['detected_licenses'] and d['language']!='Markdown'
     assert hashlib.sha1(t.encode()).hexdigest()==d['id']
    else:
     assert d['source_file'].startswith('finemath-4plus/train-') and d['language']=='en' and d['url'].startswith(('http://','https://'))
    tokens[d['language']]+=n
   low=min(low,rank);high=max(high,rank);total+=n
 assert h.hexdigest()==s['sha256'] and total==s['tokens'] and i==s['rows']
 return k,list(seen.keys()),list(ids),total,low,high,tokens,ratings,votes
if __name__=='__main__':
 start=time.monotonic()
 stats={k:readexport(k) for k in sources}
 tasks=sorted([(k,s) for k,data in stats.items() for s in data['shards']],key=lambda x:-x[1]['tokens'])
 paths=[BASE/s['path'] for k,s in tasks]
 assert len(set(paths))==len(paths) and set(paths)==set(BASE.rglob('*.jsonl'))
 allhashes=set();uids={k:set() for k in stats};tally=Counter();freq={k:Counter() for k in stats};bands={k:Counter() for k in stats};low={k:float('inf') for k in stats};high={k:-1. for k in stats}
 print('validating',len(paths),time.ctime(),flush=True)
 with mp.get_context('fork').Pool(44) as pool, ThreadPoolExecutor(1) as run:
  audit=run.submit(scan,paths)
  for ix,res in enumerate(pool.imap_unordered(verify,tasks),1):
   k,hs,ids,total,l,h,tokens,ratings,votes=res
   assert allhashes.isdisjoint(hs) and uids[k].isdisjoint(ids)
   allhashes.update(hs);uids[k].update(ids);tally[k]+=total;freq[k]+=tokens;bands[k]+=ratings;low[k]=min(l,low[k]);high[k]=max(h,high[k])
   if ix%10==0:print('verified',ix,round(time.monotonic()-start,1),'seconds',flush=True)
  flagged=audit.result()
  assert not flagged,len(flagged)
 for k in stats:
  assert len(uids[k])==stats[k]['rows'] and tally[k]==targets[k]==stats[k]['tokens']
  assert freq[k]==stats[k]['tokens_by_subset'] and low[k]==stats[k]['quality_floor']
  print(k,len(uids[k]),tally[k],low[k],high[k],freq[k],bands[k])
 report=dict(verified_files=len(paths),distinct_documents=len(allhashes),tokens=tally,bytes=sum(s['bytes'] for k,s in tasks),min_rank=low,max_rank=high,credential_pattern_matches=len(flagged),documents={k:len(v) for k,v in uids.items()},tokenizer_sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),inputs={k:hashlib.sha256(Path('logs',k+'-export.json').read_bytes()).hexdigest() for k in stats})
 Path('logs/verified.json').write_bytes(j.dumps(report,option=j.OPT_INDENT_2))
 print('VERIFIED',report,time.ctime())

