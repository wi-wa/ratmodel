from candidates import *
reply=re.compile(r'(?im)^REPLY\s*\[(-?\d+)\s+(?:up)?votes?\]:')
theorem=re.compile(r'\\begin\{(?:theorem|lemma|proposition|corollary|thm|lem|prop|cor|claim|theo|propo)\*?\}',re.I)
proof_start=re.compile(r'\\begin\{(?:proof|pf|prf|proofsketch)\*?\}',re.I)
proof_end=re.compile(r'\\end\{(?:proof|pf|prf|proofsketch)\*?\}',re.I)
formal=re.compile(r'(?i)\b(?:theorem|lemma|proposition|qed|proof|theory|definition|corollary|theorem|begin|exact|induction|theorems|tactic|by_cases|apply)\b|\$p ')
def assess(t,m):
 k=m.get('set_name') or m.get('config') or m.get('subset_name')
 n=len(t)
 if n<350 or n>104000:return None
 if k=='stack_exchange':
  q=int(m.get('score',0))
  if q<5:return None
  a=max([int(r) for r in reply.findall(t)] or [-1])
  if a<2:return None
  return k,3000+min(400,q)+min(400,a),dict(question_votes=q,best_reply_votes=a)
 if k=='arxiv':
  if n<6000 or '\\begin{' not in t or '\\end{document}' not in t or '\\begin{document}' not in t:return None
  a=len(proof_start.findall(t))
  if a<2:return None
  b=len(proof_end.findall(t))
  if a!=b:return None
  thm=len(theorem.findall(t))
  if thm<2:return None
  core=t.split('\\begin{document}',1)[1].split('\\end{document}',1)[0].split('\\begin{thebibliography}',1)[0]
  eff=len(core)
  if eff<4000 or eff<n*.5:return None
  prose=sum(core.count(x) for x in (' the ',' of ',' is ',' that ',' we ',' and ',' by ',' for ',' from ',' in ',' to ',' follows ',' implies ',' since '))
  if prose<eff*.003:return None
  density=10000*min(a,thm)/eff
  r=round(27*math.log1p(min(a,thm))+18*math.log1p(min(6,density))+10*min(1,prose/(eff*.012))+5*int('\\begin{abstract}' in t),6)
  return k,r,dict(proof_pairs=a,theorem_environments=thm,proofs_per_10k_chars=round(density,4),exposition_words=prose)
 if k=='curated':
  if not m.get('file','').startswith('formal/') or n<1500:return None
  hits=len(formal.findall(t))
  if hits<8 or hits<n*.00055 or t.count('\n')<20:return None
  return k,1000+min(hits,900),dict(formal_markers=hits)
 if k=='wiki':
  if '\\begin{proof}' not in t or '\\end{proof}' not in t or not theorem.search(t):return None
  return k,2000+min(t.count('\\end{proof}'),99),dict(proof_pairs=t.count('\\end{proof}'))
 return None
def proof(x):
 path=local(x)
 w=Writer(x)
 articles=[];by=collections.Counter()
 def put(t,m,index,rating):
  k,rank,metrics=rating
  uid=xxhash.xxh3_128_hexdigest(t.encode())
  w.add(dict(id=uid,text=t,subset=k,metadata=m,score=m.get('score'),quality_signals=metrics,selection_rank=rank,source_row=index),rank)
  by[k]+=1
 for idx,line in enumerate(gzip.open(path,'rb')):
  d=j.loads(line);t=d['text'];m=d['meta']
  result=assess(t,m)
  if not result:continue
  if result[0]=='arxiv':articles.append((t,m,idx,result))
  else:put(t,m,idx,result)
 print('eligible',path.name,len(articles),sum(len(x[0]) for x in articles),dict(by),flush=True)
 # ArXiv is scored within all 21 shards. Only the most proof-rich candidates need tokenizing.
 articles.sort(key=lambda r:-r[3][1])
 n=0
 for row in articles:
  put(*row);n+=len(row[0])
  if n>=232000000:break
 w.close()
if __name__=='__main__':runpool(proof,files('proof'),21)

