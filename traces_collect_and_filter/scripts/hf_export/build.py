from pathlib import Path
import csv, os, re, hashlib, orjson as j, sys, time
from collections import Counter, defaultdict
T=Path('outputs/hf-ratmodel-traces-20261223')
R=Path('../traces/stage_tables/m1209_073133')
H=Path('outputs/hf-ratmodel-20261221')
A=Path('../traces/agentic_cleaned_traces_sft/agentic_cleaned_traces_sft.jsonl')
K=sorted(Path('../traces/cleaned_kimi_sft').glob('*.jsonl'))
stages=['pretrain','cooldown','sft']
os.umask(0o077)
T.mkdir(exist_ok=True)


import subprocess as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_config import get
USER=get('CLUSTER_USER').encode()  # the account name to flag in exported text
patterns={
'hub':rb'\bhf_[a-zA-Z0-9]{28,}',
'openai':rb'\bsk-(?:(?:proj|svcacct|ant-api[0-9]+|or-v1)-)?[a-zA-Z0-9_-]{34,}',
'github':rb'\b(?:gh[pours]_[a-zA-Z0-9]{31,}|github_pat_[A-Za-z0-9_]{35,})',
'cloud':rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9_-]{24,}|sk_live_[a-zA-Z0-9]{20,}',
'private_key':rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
'auth':rb'(?i:bearer) [0-9a-zA-Z_.~+/=-]{32,}|eyJ[a-zA-Z0-9_-]{12,}\.eyJ[a-zA-Z0-9_.-]{28,}',
'credential_url':rb'https?://[A-Za-z0-9_.-]{2,48}:[A-Za-z0-9._-]{15,90}@',
'local':b'(?i:'+re.escape(USER)+b'|birget\\.uib\\.no|/home/'+re.escape(USER.rstrip(b'0123456789'))+b'|/cluster/work/projects/nn[0-9]+k|/root/agents/projects/ratmodel)',
}


patterns2={
'config':rb'''(?i:(?:api[-_]?key|api[-_]?secret|secret[_-]?access[_-]?key|auth[_-]?token|access[_-]?token|client[_-]?secret|private[_-]?key|password)(?:\\*["'])?\s*[:=]\s*(?:\\*["'])?)[A-Za-z0-9./+_=-]{22,}''',
'url_access':rb'(?i:[?&](?:x-amz-signature|x-goog-signature|signature|access_token|auth_token|api_key|apikey|client_secret|token)=)[a-zA-Z0-9%+/=_~.-]{24,}',
'keybody':rb'\b(?:MII[EJCFI][A-Za-z0-9+/]{4,}B[A-Za-z0-9+/]*[A-Za-z0-9+/]{26,}|b3BlbnNzaC1rZXktdjEAAAA[A-Za-z0-9+/]{25,})',
'stores':rb'(?:mongodb(?:\+srv)?|redis|mysql|postgres(?:ql)?)://[^:/\s\\"@]{1,40}:[^@/\s\\"<>]{8,80}@',
'vendor':rb'\b(?:glpat-[A-Za-z0-9_-]{20,}|dapi[a-z0-9]{32}|npm_[A-Za-z0-9]{36}|SG\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{35,}|ya29\.[A-Za-z0-9._-]{30,}|AKIA[A-Z0-9]{16})',
}


# Replace credentials in string values, including nested JSON tool arguments.
simple={**patterns,**patterns2}
simple.pop('local');simple.pop('config');simple.pop('private_key')
simple['openai']=rb'\bsk-(?:(?:proj|svcacct|ant-api[0-9]+|or-v1)-[a-zA-Z0-9_-]{27,}|[A-Za-z0-9]{32,})'
simple['keybody']=rb'\b(?:MII[EJCFI][A-Za-z0-9+/]{4,}B[A-Za-z0-9+/]{26,}|b3BlbnNzaC1rZXktdjEAAAA[A-Za-z0-9+/]{25,})'
pem=re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----.*?-----END (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',re.S|re.ASCII)
keyfrag=re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----(?:(?:\s|\\+[rn])*[A-Za-z0-9+/=]{20,})*',re.ASCII)
part=re.compile('|'.join('(?:'+v.decode()+')' for v in simple.values()),re.ASCII)
conf=re.compile('('+patterns2['config'].decode().rsplit('[A-Za-z0-9./+_=-]',1)[0]+r')([A-Za-z0-9./+_=-]{22,})',re.ASCII)
fast=re.compile(r'(?i:private key|api[-_]?key|api[-_]?secret|secret[_-]?access|auth[_-]?token|access[_-]?token|client[_-]?secret|private[_-]?key|password|signature=|token=)|hf_|sk-|gh[pours]_|github_pat_|AKIA|ASIA|AIza|xox|sk_live_|[Bb]earer |eyJ|://|MII|b3BlbnNz|glpat-|dapi|npm_|SG\.|ya29\.',re.ASCII)
def sanitize(d):
 count=0
 def clean(v):
  nonlocal count
  if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
  if isinstance(v,list):return list(map(clean,v))
  if not isinstance(v,str) or not fast.search(v):return v
  def repl(m):
   nonlocal count
   t=m[0]; count+=1
   if t.startswith(('?','&')):return t.split('=',1)[0]+'=REDACTED'
   if '://' in t and t.endswith('@'):return t.split('://',1)[0]+'://REDACTED@'
   return 'REDACTED'
  def key(m):
   nonlocal count
   t=m[2]
   if (len(set(t))<10 or not any(c.isdigit() for c in t) or not any(c.isalpha() for c in t)) and len(t)<50:return m[0]
   count+=1
   return m[1]+'REDACTED'
  fragment=pem.sub(repl,v)
  fragment=keyfrag.sub(repl,fragment)
  fragment=part.sub(repl,fragment)
  return conf.sub(key,fragment)
 for key in ('messages','conversations','meta','tools'):
  if key in d:d[key]=clean(d[key])
 if 'meta' in d:j.loads(d['meta'])
 d['redactions']=count
 return d


import itertools, multiprocessing as mp
datasets={'nemotron':'nvidia/Nemotron-SFT-Agentic-v4','openresearcher':'OpenResearcher/OpenResearcher-Dataset','openthoughts':'open-thoughts/OpenThoughts-Agent-SFT-100K','termgrade':'ai-and/termgrade-trajectories','open_swe':'nvidia/Open-SWE-Traces','qwen_agentic':'noguardrails','kimi_k2_7':'cm00cm/kimi-k2.7-open-perfectblend-regenerated'}
expected={'nemotron':44436,'openresearcher':16506,'openthoughts':17239,'termgrade':21674,'open_swe':13648,'qwen_agentic':3679,'kimi_k2_7':801576}
hits=defaultdict(set)
for f in ['source-screen.json','source2-screen.json']:
 for path,num,*_ in j.loads((T/f).read_bytes()):hits[path].add(num)
class Writer:
 def __init__(self,src,part=''):
  self.src=src;self.part=part
  self.d=T/'data'/'traces'/src
  self.d.mkdir(exist_ok=True,parents=True)
  self.f=None;self.shards=[];self.count=Counter()
 def add(self,d):
  row=j.dumps(d,option=j.OPT_APPEND_NEWLINE)
  if self.f and self.size+len(row)>256*1024**2:self.close()
  if self.f is None:
   self.path=self.d/f'{self.src}{self.part}-{len(self.shards):05}.jsonl'
   self.f=self.path.with_suffix('.part').open('wb',buffering=1<<20)
   self.digest=hashlib.sha256();self.size=0;self.rows=0
  self.f.write(row);self.digest.update(row);self.rows+=1;self.size+=len(row)
  self.count['total']+=1
  for stage in d['stages']:self.count[stage]+=1
  for stage in d['partial_stages']:self.count['partial_'+stage]+=1
  if d['redactions']:self.count['masked_rows']+=1;self.count['masked_values']+=d['redactions']
  if d.get('model_id')=='moonshotai/Kimi-K3':self.count['kimi_k3']+=1
 def close(self):
  if not self.f:return
  self.f.close();self.f=None
  self.path.with_suffix('.part').replace(self.path)
  self.shards.append(dict(path=str(self.path.relative_to(T)),rows=self.rows,bytes=self.size,sha256=self.digest.hexdigest(),source=self.src))
  print(self.path.name,self.rows,self.size,flush=True)
 def finish(self):
  self.close()
  return self.src,self.count,self.shards
def name_of(st):
 return [k for k in stages if st[k]=='1']
def qwen_meta(s,m):
 if s=='qwen_agentic':
  for k in ['model_server','files_archive','sandbox','egress']:m.pop(k,None)
  return j.dumps(m).decode()
 return None
def agentic(_):
 writers={s:Writer(s) for s in datasets if s!='kimi_k2_7'}
 unique=set(); check=Counter()
 with (R/'agentic_traces.csv').open() as f,A.open('rb',buffering=4<<20) as g:
  for row,(line,u) in enumerate(itertools.zip_longest(g,csv.DictReader(f)),1):
   d=j.loads(line);s=d['source']
   assert u['trace_id']==d['id'] and u['source']==s and row==int(u['jsonl_line_1based'])
   st=name_of(u)
   if not st:continue
   assert u['held_out']=='0' and u['pretrain']=='0'
   jm=j.loads(d['meta'])
   mod=jm.get('model_id') or jm.get('model') or None
   slim=qwen_meta(s,jm)
   if slim is not None:d['meta']=slim
   assert (mod=='moonshotai/Kimi-K3')==(u['kimi_k3']=='1')
   uid=s+':'+str(row)
   assert uid not in unique;unique.add(uid)
   d.update(trace_uid=uid,source_dataset=datasets[s],model_id=mod,stages=st,partial_stages=[k for k in st if u[k+'_partial']=='1'],redactions=0)
   if row in hits[str(A)]:d=sanitize(d)
   writers[s].add(d)
  assert row==117320
 return [w.finish() for w in writers.values()]
def kimi(k):
 path=K[k];s='kimi_k2_7';w=Writer(s,f'-part{k}')
 with (R/'kimi_k2_7.csv').open() as f,path.open('rb',buffering=4<<20) as g:
  entries=(row for row in csv.DictReader(f) if row['shard_0based']==str(k))
  for row,(line,u) in enumerate(itertools.zip_longest(g,entries),1):
   d=j.loads(line); idx=d['id']
   assert str(idx)==u['conversation_id'] and int(u['jsonl_line_1based'])==row
   st=name_of(u)
   if not st:continue
   assert u['mix_v3_split']=='train' and u['pretrain']=='1'
   n=int(u['distinct_pretrain_blocks'])
   d.update(trace_uid=s+':'+str(idx),source=s,source_dataset=datasets[s],model_id=d['regeneration']['model'],stages=st,partial_stages=[stage for stage in ['cooldown','sft'] if stage in st and int(u[stage+'_blocks'])<n],redactions=0)
   if row in hits[str(path)]:d=sanitize(d)
   w.add(d)
 return [w.finish()]
def work(x):return agentic(x) if x==-1 else kimi(x)
def build():
 assert len(K)==4 and sum(expected.values())==918758
 with mp.get_context('fork').Pool(5) as pool:
  allshards=pool.map(work,range(-1,4))
 counts=defaultdict(Counter);parts=[]
 for group in allshards:
  for src,count,shards in group:
   counts[src].update(count);parts.extend(shards)
 for src,c in counts.items():
  assert c['total']==expected[src],(src,c,expected[src])
  print(src,dict(c))
 total=sum(counts.values(),Counter())
 assert (total['total'],total['pretrain'],total['cooldown'],total['sft'],total['kimi_k3'])==(918758,801576,599099,117113,5488),total
 assert len(parts)==len(set(x['path'] for x in parts)) and sum(x['rows'] for x in parts)==total['total']
 manifest=dict(last_run='m1209_073133',by_source=dict(counts),total=total,shards=parts)
 (T/'trace-summary.json').write_bytes(j.dumps(manifest,option=j.OPT_INDENT_2))
 print('TOTAL',total,len(parts),sum(x['bytes'] for x in parts))

if __name__=='__main__':build()
