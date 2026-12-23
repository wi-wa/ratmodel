from download import *
import gzip, collections,multiprocessing as mp, itertools,re
def work(x):
 path=local(x)
 while not path.exists():time.sleep(1)
 stats=collections.defaultdict(lambda:[0,0,0]);hist=collections.Counter();sample={}
 for i,l in enumerate(gzip.open(path)):
  d=j.loads(l); m=d["meta"];t=d['text']
  s=m.get('set_name',m.get('config','?'))
  if s not in sample: sample[s]=(list(m),str(m)[:130],len(t),list(re.findall(r'(?:[AQ]:|[Qq]uestion|[Aa]nswer)(?:[ :\n])',t))[:4])
  a=m.get('score')
  stats[s][0]+=1;stats[s][1]+=len(t);stats[s][2]+=int(a is not None)
  if a is not None:
   hist[(s,a)]+=len(t)
 print(path.name,'done',i+1,flush=True)
 return dict(stats),hist,sample
if __name__=='__main__':
 with mp.get_context("fork").Pool(21) as p:parts=p.map(work,files('proof'))
 total=collections.defaultdict(lambda:[0,0,0]);hist=collections.Counter();sample={}
 for st,h,e in parts:
  for k,v in st.items():total[k]=[x+y for x,y in zip(total[k],v)]
  hist.update(h);sample.update(e)
 print('total',dict(total));print('samples',str(sample)[:1800])
 for s in {t[0] for t in hist}:
  print(s,'scored',[(a,sum(n for (k,v),n in hist.items() if k==s and v>=a)//10**6) for a in [0,1,2,3,4,5,6,8,10,15,20,30,50,100]])

