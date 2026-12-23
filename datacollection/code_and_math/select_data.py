from candidates import *
from urllib.parse import urlsplit
from collections import Counter,defaultdict
BASE=Path('release')
DATA=BASE/'data'/'pretrain_code_and_math'
def rank(k,exclude):
 top=Path('candidates')/k;target=targets[k]
 maskfile=top/'screen.json'
 while not maskfile.is_file():time.sleep(2)
 invalid=defaultdict(list)
 for f,i in j.loads(maskfile.read_bytes()):invalid[f].append(i)
 names=sorted(top.glob('*.npy')); assert len(names)=={'fine':64,'proof':21,'stack':178}[k]
 parts=[]
 for f in names:
  z=np.load(f)
  z['rank'][invalid[str(f.with_suffix('.jsonl'))]]=-1
  parts.append(z)
 entries=np.concatenate(parts)
 start=np.cumsum([0]+[len(z) for z in parts]);del parts
 print('candidate',k,len(entries),'mask',sum(map(len,invalid.values())),flush=True)
 # Stable, uncorrelated tie breaks within a score, irrespective of file/language ordering.
 rng=np.random.default_rng(20261223)
 shuffled=rng.permutation(len(entries))
 order=shuffled[np.argsort(-entries['rank'][shuffled],kind='stable')]
 hashes=entries['hash'];tk=entries['tokens'];rk=entries['rank']
 rem=target;chosen=[];dups=0;tail=[]
 for i in order:
  if rk[i]<0:break
  h=hashes[i]
  if h in exclude:dups+=1;continue
  exclude.add(h)
  if tail or int(tk[i])>rem:
   tail.append(i)
   if len(tail)==4000:break
  else:
   chosen.append(i);rem-=int(tk[i])
   if rem==0:break
 assert rem<32769 and chosen,(k,rem)
 print(k,'base',len(chosen),rem,rk[chosen[-1]],'duplicates',dups,flush=True)
 # Adjust only the boundary to fit whole documents to the budget.
 if rem>0:
  fit=None;back=0
  for n in range(6):
   budget=rem+sum(int(tk[i]) for i in chosen[len(chosen)-n:])
   cand=[]
   a={}
   for jx,i in enumerate(tail):
    t=int(tk[i])
    if t==budget:cand=[i];break
    if budget-t in a:cand=[a[budget-t],i];break
    a[t]=i
   if cand:fit=cand;back=n;break
  if fit:
   for i in range(back):
    z=chosen.pop();exclude.discard(hashes[z])
   chosen.extend(fit)
  else:
   z=min(tail,key=lambda i:abs(int(tk[i])-rem))
   if abs(int(tk[z])-rem)<rem:chosen.append(z)
  for i in tail:
   if i not in chosen[-2:]:exclude.discard(hashes[i])
 total=int(tk[chosen].sum());assert abs(total-target)<5000
 choice=np.zeros(len(entries),bool);choice[chosen]=True
 print('selected',k,len(chosen),total,'min rank',rk[chosen].min(),'max rank',rk[chosen].max(),flush=True)
 num=int(choice.sum());assert num==len(chosen)
 # Save choices before sharding to support resuming and independent verification.
 np.savez(top/'selection.npz',choice=choice,bounds=start,doc_count=num,tokens=total)
 return names,choice,start,dict(rows=num,tokens=total,quality_floor=float(rk[chosen].min()),quality_mean=float(rk[chosen].mean()),screened_out=sum(map(len,invalid.values())),duplicates_skipped=dups)
class Shards:
 def __init__(self,k):
  self.k=k;self.d=DATA/sources[k];self.d.mkdir(exist_ok=True,parents=True)
  self.f=None;self.parts=[];self.count=0;self.tokens=0
  self.by=Counter();self.docs=Counter();self.integer=Counter();self.dom=Counter();self.maxscore=-1
 def close(self):
  if not self.f:return
  self.f.close();self.f=None
  self.path.with_suffix('.tmp').replace(self.path)
  self.parts.append(dict(path=str(self.path.relative_to(BASE)),sha256=self.sha.hexdigest(),bytes=self.size,rows=self.n,tokens=self.nt))
 def append(self,line):
  if self.f and self.size+len(line)>256*1024**2:self.close()
  if not self.f:
   self.path=self.d/f'{sources[self.k]}-{len(self.parts):05}.jsonl'
   self.f=self.path.with_suffix('.tmp').open('wb',buffering=2<<20)
   self.size=0;self.n=0;self.nt=0;self.sha=hashlib.sha256()
  d=j.loads(line)
  n=d['token_count']; sub=d.get('subset',d.get('language'))
  self.tokens+=n;self.count+=1;self.n+=1;self.nt+=n;self.size+=len(line)
  self.by[sub]+=n;self.docs[sub]+=1;self.integer[str(d.get('int_score'))]+=n
  if self.k=='stack':self.dom[d['repo_name']]+=n
  if self.k=='fine':self.dom[urlsplit(d['url']).netloc]+=n
  self.sha.update(line);self.f.write(line)
def emit(k,names,choice,start,stats):
 w=Shards(k)
 for jx,f in enumerate(names):
  bits=choice[start[jx]:start[jx+1]]
  with f.with_suffix('.jsonl').open('rb',buffering=4<<20) as inp:
   for line,sel in zip(inp,bits,strict=True):
    if sel:w.append(line)
 w.close();assert w.tokens==stats['tokens'] and w.count==stats['rows']
 stats.update(shards=w.parts,bytes=sum(a['bytes'] for a in w.parts),tokens_by_subset=w.by,rows_by_subset=w.docs,tokens_by_int_score=w.integer,largest_contributors=w.dom.most_common(10))
 print('DONE',k,w.count,w.tokens,len(w.parts),w.by,w.integer,w.dom.most_common(3),time.ctime(),flush=True)
 dest=Path('logs')/(k+'-export.json');tmp=dest.with_suffix('.tmp')
 tmp.write_bytes(j.dumps(stats,option=j.OPT_INDENT_2));tmp.replace(dest)
if __name__=='__main__':
 seen=set()
 with ThreadPoolExecutor(3) as pool:
  jobs=[]
  for k in ('fine','proof','stack'):
   inputs=rank(k,seen)
   jobs.append(pool.submit(emit,k,*inputs))
  for job in jobs:job.result()

