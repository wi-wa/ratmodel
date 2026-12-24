from download import *

import os,re
import subprocess as sp
patterns={
'hub':rb'\bhf_[a-zA-Z0-9]{28,}',
'openai':rb'\bsk-(?:(?:proj|svcacct|ant-api[0-9]+|or-v1)-)?[a-zA-Z0-9_-]{34,}',
'github':rb'\b(?:gh[pours]_[a-zA-Z0-9]{31,}|github_pat_[A-Za-z0-9_]{35,})',
'cloud':rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9_-]{24,}|sk_live_[a-zA-Z0-9]{20,}',
'private_key':rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
'auth':rb'(?i:bearer) [0-9a-zA-Z_.~+/=-]{32,}|eyJ[a-zA-Z0-9_-]{12,}\.eyJ[a-zA-Z0-9_.-]{28,}',
'credential_url':rb'https?://[A-Za-z0-9_.-]{2,48}:[A-Za-z0-9._-]{15,90}@',
# Account names are private, so they come from the environment ("|" between them) and are not kept here.
'local':b'(?i:'+b'|'.join([re.escape(n).encode() for n in os.environ.get('RATMODEL_PRIVATE_NAMES','').split('|') if n]+[rb'birget\.uib\.no',rb'/cluster/work/projects/nn[0-9]+k',rb'/root/agents/projects/ratmodel'])+b')',
}

patterns2={
'config':rb'''(?i:(?:api[-_]?key|api[-_]?secret|secret[_-]?access[_-]?key|auth[_-]?token|access[_-]?token|client[_-]?secret|private[_-]?key|password)(?:\\*["'])?\s*[:=]\s*(?:\\*["'])?)[A-Za-z0-9./+_=-]{22,}''',
'url_access':rb'(?i:[?&](?:x-amz-signature|x-goog-signature|signature|access_token|auth_token|api_key|apikey|client_secret|token)=)[a-zA-Z0-9%+/=_~.-]{24,}',
'keybody':rb'\b(?:MII[EJCFI][A-Za-z0-9+/]{4,}B[A-Za-z0-9+/]*[A-Za-z0-9+/]{26,}|b3BlbnNzaC1rZXktdjEAAAA[A-Za-z0-9+/]{25,})',
'stores':rb'(?:mongodb(?:\+srv)?|redis|mysql|postgres(?:ql)?)://[^:/\s\\"@]{1,40}:[^@/\s\\"<>]{8,80}@',
'vendor':rb'\b(?:glpat-[A-Za-z0-9_-]{20,}|dapi[a-z0-9]{32}|npm_[A-Za-z0-9]{36}|SG\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{35,}|ya29\.[A-Za-z0-9._-]{30,}|AKIA[A-Z0-9]{16})',
}

patterns.update(patterns2)
patterns['private_key']=rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED |PGP )?(?:PRIVATE|SECRET) KEY(?: BLOCK)?-----'
def scan(paths):
 if 'RATMODEL_PRIVATE_NAMES' not in os.environ:raise ValueError('set RATMODEL_PRIVATE_NAMES: the private names to screen for, "|" between them (it may be empty)')
 pat=b'|'.join(b'(?:'+p+b')' for p in patterns.values())
 args=['rg','--no-config','--no-ignore','--no-heading','--with-filename','--line-number','--only-matching','--threads','16','--no-unicode','-a','--',pat.decode()]+list(map(str,paths))
 proc=sp.Popen(args,stdout=sp.PIPE);hits=set()
 for line in proc.stdout:
  path,row,_=line.rstrip(b'\n').split(b':',2)
  hits.add((path.decode(),int(row)-1))
 assert proc.wait() in (0,1)
 return sorted(hits)
def audit(k):
 out=Path('candidates')/k/'screen.json'
 expected={'fine':64,'proof':21,'stack':178}[k]
 while True:
  names=sorted(out.parent.glob('*.npy'))
  if len(names)==expected:break
  if len(names)>expected:raise ValueError(len(names))
  time.sleep(3)
 result=scan([p.with_suffix('.jsonl') for p in names])
 tmp=out.with_suffix('.tmp')
 tmp.write_bytes(j.dumps(result));tmp.replace(out)
 print(k,len(names),'checked',len(result),'rows excluded',time.ctime(),flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(audit,sys.argv[1:]))

