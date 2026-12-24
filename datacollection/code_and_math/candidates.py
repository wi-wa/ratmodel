from download import *
import multiprocessing as mp, collections, re, base64, os, math, numpy as np, tiktoken, xxhash, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc, gzip
os.umask(0o077);pa.set_cpu_count(1)
TOKENIZER=Path(__file__).resolve().parents[2]/'pretrain'/'tokenizer'/'tokenizer.json'  # the repository's copy
assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()=='1077325f6221991895e703418dbc0787a7fb5488a6623807830e588ee4aa10cc'
spec=j.loads(TOKENIZER.read_bytes())
enc=tiktoken.Encoding(name='ratmodel32k',pat_str=spec['pattern'],mergeable_ranks={base64.b64decode(t):r for r,t in enumerate(spec['tokens'])},special_tokens={**dict(spec['special']),'<|endoftext|>':spec['eos']})
sources={'fine':'finemath-4plus','proof':'proof-pile','stack':'stack-edu'}
targets={'fine':1500000000,'proof':1000000000,'stack':1500000000}
# Candidate indices use one row per complete document.
dt=np.dtype([('rank','f8'),('hash','S32'),('offset','u8'),('bytes','u4'),('tokens','u4')])
def fingerprint(t):return xxhash.xxh3_128_hexdigest(' '.join(t.split()).encode('utf8'))
def supported(t):
 return t and '\x00' not in t and '\ufffd' not in t and len(t)>=240 and t.count('\n')<6000
def folder(x):return Path('candidates')/x['source']
def stem(x):return folder(x)/(x['path'].replace('/','-').split('.')[0])
class Writer:
 def __init__(self,x):
  self.p=stem(x);self.p.parent.mkdir(parents=True,exist_ok=True)
  self.f=self.p.with_suffix('.part').open('wb',buffering=2<<20)
  self.records=[];self.toks=0;self.rej=collections.Counter();self.x=x
 def add(self,d,rank):
  t=d['text']
  if not supported(t):self.rej['invalid_or_short']+=1;return
  n=len(enc.encode_ordinary(t))
  if n<112 or n>32768:self.rej['tokens']+=1;return
  d['token_count']=n
  d['source']=sources[self.x['source']]
  d['source_file']=self.x['path']
  line=j.dumps(d,option=j.OPT_APPEND_NEWLINE)
  self.records.append((rank,fingerprint(t),self.f.tell(),len(line),n))
  self.f.write(line);self.toks+=n
 def close(self):
  self.f.close()
  self.p.with_suffix('.part').replace(self.p.with_suffix('.jsonl'))
  idx=np.asarray(self.records,dtype=dt)
  with self.p.with_suffix('.idxpart').open('wb') as f:np.save(f,idx)
  self.p.with_suffix('.idxpart').replace(self.p.with_suffix('.npy'))
  print(self.x['source'],self.x['path'],len(idx),self.toks,dict(self.rej),flush=True)
def runpool(fn,items,n):
 items=[x for x in items if not stem(x).with_suffix('.npy').exists()]
 start=time.monotonic()
 with mp.get_context('fork').Pool(n) as pool:
  for _ in pool.imap_unordered(fn,items,chunksize=1):pass
 print('done',len(items),round(time.monotonic()-start,1),flush=True)

