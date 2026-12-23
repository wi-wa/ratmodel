import hashlib, os,time,random,sys, requests, orjson as j
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
root=Path('inputs')
def files(k):
 return [x for x in j.loads((root/(k+'.json')).read_bytes()) if x['path'].endswith(('.jsonl.gz','.parquet'))]
def local(x):
 return root/x['source']/x['path']
def url(x):
 return f"https://huggingface.co/datasets/{x['repo']}/resolve/{x['revision']}/{x['path']}"
def fetch(x):
 dest=local(x);dest.parent.mkdir(exist_ok=True,parents=True)
 if dest.is_file() and dest.stat().st_size==x['size']:return 0
 tmp=dest.with_suffix(dest.suffix+'.part')
 for i in range(6):
  try:
   offset=tmp.stat().st_size if tmp.exists() else 0
   if offset<x['size']:
    headers={'Accept-Encoding':'identity','User-Agent':'ratmodel-data/1.0'}
    if offset:headers['Range']=f'bytes={offset}-'
    with requests.get(url(x),headers=headers,stream=True,timeout=(20,95)) as r:
     r.raise_for_status()
     if r.status_code==200:offset=0
     elif r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {offset}-')
     with tmp.open('ab' if offset else 'wb') as out:
      for block in r.iter_content(2**20):out.write(block)
   assert tmp.stat().st_size==x['size'],tmp.stat().st_size
   with tmp.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
   if digest!=x['sha256']:
    tmp.rename(tmp.with_suffix('.invalid'+str(i)))
    raise ValueError('mismatch')
   tmp.replace(dest)
   return x['size']
  except Exception as e:
   print('retry',i,dest,type(e).__name__,getattr(getattr(e,'response',None),'status_code',''),flush=True)
   time.sleep(min(25,2**i)+random.random())
 raise RuntimeError(str(dest))
def bulk(items,n=10):
 start=time.time(); b=0; errors=[]
 with ThreadPoolExecutor(n) as pool:
  jobs={pool.submit(fetch,x):x for x in items}
  for i,f in enumerate(as_completed(jobs)):
   try:b+=f.result()
   except Exception as e:errors.append(str(e))
   if i%5==0 or i==len(items)-1 or i<4:print(i+1,'/',len(items),local(jobs[f]),round(b/1e9,2),'GB',round(time.time()-start,1),'s',flush=True)
 if errors:raise RuntimeError(errors)
if __name__=='__main__':
 if sys.argv[1]=='first':
  fs=files('fine'); ps=files('proof'); ss=files('stack')
  items=[fs[0],ps[0],next(x for x in ss if x['path'].startswith('Python/')),files('utter')[0],files('stack_ids')[0]]+ps[1:]+fs[1:]
  bulk(items,12)
 else:
  bulk([x for key in sys.argv[1:] for x in files(key)],12)

