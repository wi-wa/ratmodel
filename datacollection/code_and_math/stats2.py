from download import *
import pyarrow as pa,pyarrow.parquet as pq,numpy as np,multiprocessing as mp,collections,gzip
def task(x):
 p=local(x)
 ty=x['source']
 if ty=='fine':
  tab=pq.read_table(p,columns=['token_count','score','char_count','language_score'],use_threads=False)
  a=tab['token_count'].to_numpy();s=tab['score'].to_numpy();l=tab['char_count'].to_numpy();v=tab['language_score'].to_numpy();base=(l>=450)&(l<=65000)&(v>=.65)
 else:
  tab=pq.read_table(p,columns=['length_bytes','score','license_type'],use_threads=False)
  a=tab['length_bytes'].to_numpy();s=tab['score'].to_numpy();base=(tab['license_type'].to_numpy()=='permissive')&(a>500)&(a<=65000)
 return p.parent.name, len(a), np.array([(a[base&(s>=cut)]).sum() for cut in (3.25,3.5,3.625,3.75,3.875,4,4.125,4.25,4.375,4.5,4.625,4.75,4.875,5)]), int(base.sum())
if __name__=='__main__':
 groups=collections.defaultdict(list)
 with mp.get_context('fork').Pool(14) as pool:
  for src,count,arr,accepted in pool.imap_unordered(task,[x for x in files('fine')+files('stack_ids') if local(x).exists()],chunksize=1):
   groups[src].append((count,arr,accepted))
 sums=[]
 for k in sorted(groups):
  v=groups[k]; a=sum(l[1] for l in v);print(k,len(v),sum(l[0] for l in v),sum(l[2] for l in v),(a//1000000).tolist())
  if k!='finemath-4plus':sums.append(a)
 print('total code MB',(sum(sums)//1000000).tolist())

