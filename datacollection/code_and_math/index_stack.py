from download import *
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, numpy as np
import multiprocessing as mp
pa.set_cpu_count(1)
def acceptable(b):
 return pc.and_(pc.and_(pc.greater_equal(b['score'],3.125),pc.equal(b['license_type'],'permissive')),pc.and_(pc.greater_equal(b['length_bytes'],450),pc.less_equal(b['length_bytes'],90000)))
def ixfile(x):return Path('official')/(local(x).parent.name+'-'+local(x).stem+'.npz')
def make(x):
 p=local(x); dest=ixfile(x)
 if dest.exists():return
 out=[];seen=0
 for b in pq.ParquetFile(p).iter_batches(batch_size=65536,columns=['blob_id','score','int_score','license_type','length_bytes'],use_threads=False):
  seen+=b.num_rows
  v=b.filter(acceptable(b))
  if not v.num_rows:continue
  out.append((np.asarray(v['blob_id'].to_pylist(),dtype='S40'),v['score'].to_numpy(),v['int_score'].to_numpy(),v['length_bytes'].to_numpy()))
 with dest.with_suffix('.part').open('wb') as f:
  np.savez(f,**{k:np.concatenate(c) for k,c in zip(['id','score','int_score','size'],zip(*out))})
 dest.with_suffix('.part').replace(dest)
 print(p.parent.name,p.stem,seen,sum(len(a[0]) for a in out),flush=True)
if __name__=='__main__':
 Path('official').mkdir(exist_ok=True)
 paths=[x for x in files('stack_ids') if not x['path'].startswith('Markdown/')]
 with mp.get_context('fork').Pool(14) as pool: pool.map(make,paths)
 print('DONE',len(paths))

