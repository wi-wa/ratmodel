from candidates import *
from index_stack import acceptable,ixfile
official={}
def loadindex():
 for fn in sorted(Path('official').glob('*.npz')):
  lang=fn.name.split('-')[0]
  with np.load(fn) as npz:
   official.setdefault(lang,[]).append(np.rec.fromarrays([npz['id'],npz['score'],npz['int_score'].astype('i1'),npz['size'].astype('i8')],names='blob,score,intscore,size'))
 for lang in sorted(official):
  t=np.concatenate(official[lang]);official[lang]=t[np.argsort(t['blob'])]
 assert len(official)==14
 print('official IDs indexed',sum(len(t) for t in official.values()),flush=True)
generated=re.compile(r'(?:generated (?:by|automatically)|do not edit|auto[- ]?generated|@generated\b|machine generated|automatically generated)',re.I)
exclude=re.compile(r'(?i)(?:^|/)(?:node_modules|vendor|third[_-]?party|dist|generated|build|\.venv|venv|coverage)/|(?:\.min|\.bundle)\.(?:js|ts)$|(?:^|/)(?:package-lock|yarn\.lock|composer\.lock)')
def stack(x):
 p=local(x)
 while not p.exists():time.sleep(3)
 w=Writer(x);i=0
 table=official[p.parent.name]; keys=table['blob']
 for b in pq.ParquetFile(p).iter_batches(batch_size=14000,use_threads=False):
  sel=pc.and_(acceptable(b),pc.equal(b['download_success'],True))
  idx=pc.indices_nonzero(sel).to_pylist();cut=b.filter(sel)
  blobs=np.asarray(cut['blob_id'].to_pylist(),dtype='S40')
  positions=np.searchsorted(keys,blobs)
  for off,pos,d in zip(idx,positions,cut.to_pylist()):
   if pos>=len(table) or keys[pos].decode()!=d['blob_id'] or table['score'][pos]!=d['score'] or table['intscore'][pos]!=d['int_score'] or table['size'][pos]!=d['length_bytes']:
    w.rej['official_mismatch']+=1;continue
   if not d['detected_licenses'] or not any(not k.startswith('LicenseRef') or 'public-domain' in k for k in d['detected_licenses']):w.rej['license']+=1;continue
   t=d['text']
   if not t or not d['repo_name'] or not d['path'] or exclude.search(d['path']) or generated.search(t[:1700]):w.rej['path_or_generated']+=1;continue
   if not 450<=len(t)<=90000 or hashlib.sha1(t.encode()).hexdigest()!=d['blob_id']:w.rej['blob_or_length']+=1;continue
   if t.count('\n')<6 or len(t)>140*(t.count('\n')+1):w.rej['minified']+=1;continue
   ll=t.splitlines()
   if max(map(len,ll))>3000 or (len(ll)>50 and len(set(ll))<.24*len(ll)): w.rej['long_or_repetitive']+=1;continue
   w.add(dict(id=d['blob_id'],text=t,score=d['score'],int_score=d['int_score'],language=d['language'],repo_name=d['repo_name'],path=d['path'],license_type=d['license_type'],detected_licenses=d['detected_licenses'],source_row=i+off),d['score'])
  i+=b.num_rows
 w.close()
if __name__=='__main__':
 loadindex()
 todo=[x for x in files('stack') if not x['path'].startswith('Markdown/')]
 todo.sort(key=lambda x:(not local(x).exists(),-x['size']))
 runpool(stack,todo,26)

