from pathlib import Path
import csv, os, re, hashlib, orjson as j, sys, time
from collections import Counter, defaultdict
T=Path('outputs/hf-ratmodel-traces-20261223')
R=Path('/data/students/wiwal2741/system/tmp/ratmodel_m1209_073133_q9lqpezn')
H=Path('outputs/hf-ratmodel-20261221')
A=Path('../traces/agentic_cleaned_traces_sft/agentic_cleaned_traces_sft.jsonl')
K=sorted(Path('../traces/cleaned_kimi_sft').glob('*.jsonl'))
stages=['pretrain','cooldown','sft']
os.umask(0o077)
T.mkdir(exist_ok=True)

from concurrent.futures import ProcessPoolExecutor
import multiprocessing, itertools
trace=j.loads((T/'trace-summary.json').read_bytes())
paths=[s['path'] for s in trace['shards']]
assert set(paths)=={str(p.relative_to(T)) for p in (T/'data').rglob('*.jsonl')} and len(set(paths))==len(paths)
def mask(st):return sum((1<<i) for i,k in enumerate(stages) if k in st)
def mrow(u):return sum((1<<i) for i,k in enumerate(stages) if int(u[k]))
def worker(spec):
 p=T/spec['path']; h=hashlib.sha256(); src=spec['source'];is_kimi=src=='kimi_k2_7'
 counts=Counter();used={}
 assert p.parent==T/'data'/'traces'/src and p.stat().st_size==spec['bytes']
 with p.open('rb',buffering=2<<20) as fp:
  for row,line in enumerate(fp,1):
   h.update(line); d=j.loads(line)
   assert line[-1:]==b'\n' and d['source']==src and d['trace_uid'].startswith(src+':')
   k=int(d['trace_uid'].split(':')[-1])
   assert k not in used and set(d['partial_stages'])<=set(d['stages']) and d['stages']
   assert set(d['stages'])<=set(stages)
   used[k]=(mask(d['stages']),mask(d['partial_stages']),None if is_kimi else d['id'])
   if is_kimi:assert d['id']==k and 'conversations' in d
   else:
    assert 'messages' in d and 'tools' in d
    meta=j.loads(d['meta'])
    if src=='qwen_agentic':assert not {'files_archive','model_server','sandbox','egress'}.intersection(meta)
   if d['redactions']:counts['masked_rows']+=1;counts['masked_values']+=d['redactions']
   msgs=d['conversations'] if is_kimi else d['messages']
   counts['turns']+=len(msgs)
   assert msgs and any(m['role']=='assistant' for m in msgs)
   if not is_kimi:
    for m in msgs:
     for c in (m.get('tool_calls') or []):
      a=c.get('function',c).get('arguments')
      if not isinstance(a,str):continue
      try:j.loads(a)
      except ValueError:counts['non_json_arguments']+=1
 assert h.hexdigest()==spec['sha256'] and len(used)==spec['rows']
 return is_kimi,used,counts
a={};k={};t=Counter()
with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('fork')) as pool:
 for is_kimi,b,c in pool.map(worker,trace['shards']):
  bucket=k if is_kimi else a
  assert bucket.keys().isdisjoint(b)
  bucket.update(b);t+=c
print('Reparsed',len(a),len(k),t,flush=True)
assert (len(a),len(k))==(117182,801576)
with open(R/'agentic_traces.csv') as f:
 for u in csv.DictReader(f):
  i=int(u['jsonl_line_1based']);m=mrow(u)
  if not m:assert i not in a;continue
  partial=mask([s for s in stages[1:] if u[s+'_partial']=='1'])
  assert u['held_out']=='0' and a.pop(i)==(m,partial,u['trace_id'])
with open(R/'kimi_k2_7.csv') as f:
 for u in csv.DictReader(f):
  i=int(u['conversation_id']);m=mrow(u)
  if not m:assert i not in k;continue
  partial=mask([s for s in stages[1:] if 0<int(u[s+'_blocks'])<int(u['distinct_pretrain_blocks'])])
  assert u['mix_v3_split']=='train' and k.pop(i)==(m,partial,None)
assert not a and not k
assert t['masked_rows']==trace['total'].get('masked_rows',0)
report=dict(sha256=hashlib.sha256((T/'trace-summary.json').read_bytes()).hexdigest(),checked_files=len(paths),exact_matches=918758,totals=t)
(T/'validation.json').write_bytes(j.dumps(report,option=j.OPT_INDENT_2))
print('Verified every ID and stage',report)

