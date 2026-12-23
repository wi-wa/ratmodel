from candidates import *
def fine(x):
 w=Writer(x);i=0
 for b in pq.ParquetFile(local(x)).iter_batches(batch_size=4096,columns=['url','text','score','int_score','language','language_score','char_count','crawl'],use_threads=False):
  sel=pc.and_(pc.greater_equal(b['score'],4.25),pc.and_(pc.greater_equal(b['language_score'],.65),pc.and_(pc.greater_equal(b['char_count'],450),pc.less_equal(b['char_count'],65000))))
  for off,row in zip(pc.indices_nonzero(sel).to_pylist(),b.filter(sel).to_pylist()):
   t=row['text']
   if row['language']!='en' or not t or not row['url'].startswith(('http://','https://')):continue
   if len(t)>2500 and t.count('\n')>20:
    lines=t.splitlines()
    if len(set(lines))<len(lines)*.36:continue
   uid=xxhash.xxh3_128_hexdigest((row['url']+'\n'+t).encode())
   w.add(dict(id=uid,text=t,url=row['url'],score=row['score'],int_score=row['int_score'],language=row['language'],language_score=row['language_score'],crawl=row['crawl'],source_row=i+off),row['score'])
  i+=b.num_rows
 w.close()
if __name__=='__main__':runpool(fine,files('fine'),32)

