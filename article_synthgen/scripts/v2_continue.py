"""Four-GPU, resumable continuation. Keep all results staged for independent review."""
import asyncio
from collections import Counter
from contextlib import closing
import fcntl
import hashlib
import os
import signal
import time

import aiohttp
import orjson

import v2_pilot as pilot
from v2_inputs import TARGET, V2, digest, validation
from v2_queue import OUT, PILOT, save

PLAN = pilot.PLANNER + """
Use empty slots when no grounded article is possible. For a rich source, look for a method, a decision and an objection before settling on briefs. Do not use knowledge of names, studies or background details absent from the evidence. Never turn a conjecture into a reported finding. Copy evidence verbatim without ellipses, commentary, or quotation marks around the passage."""
WRITE = pilot.WRITER + """
Check every empirical claim against the supplied passages. Paraphrase in your own words. Avoid direct quotations, names of commenters, inferred authorship, and claims about intentions. Preserve the scope, units, denominators and uncertainty of any reported result. Explicitly mark invented examples and assumptions as hypothetical. If the assignment overstates the evidence, correct the premise. Use your own reasoning to derive a new consequence, test or objection. Silently verify the final claims before returning the article."""
REVIEW = pilot.REVIEW + """
Each boolean is a PASS flag. Set fidelity=true only if factual claims are supported. Judge numbers and attributions against evidence, never earlier extracts. Relevance=true requires substantive work grounded in the evidence. Novelty=true requires a distinct central argument. Privacy=true means there is NO personal contact information. Evaluate each flag separately. Explicitly hypothetical reasoning is allowed. Give a specific reason for each failed flag, under 130 words total."""
PROMPTS = dict(plan=PLAN,write=WRITE,review=REVIEW)
VERSION = hashlib.sha256(orjson.dumps(PROMPTS)).hexdigest()


def request(x,stage,extra):
    req=pilot.request(x,stage,extra)
    req['messages'][0]['content']=PROMPTS[stage]
    return req


def load(shard):
    meta=orjson.loads(shard.with_suffix('.json').read_bytes())
    assert meta['release']==V2.name and meta['target']==TARGET and meta['sha256']==digest(shard)
    with shard.open('rb') as f:
        xs={x['id']:x for x in map(orjson.loads,f)}
    assert len(xs)==meta['rows'] and all(not p['meta']['held_out'] for x in xs.values() for p in x['parts'])
    return xs


def receipt(n,status,totals):
    save(OUT/'run.json',dict(shard=n,state=status,target=TARGET,totals=dict(totals),
        training_tokens=0,requires_independent_review=True,model=pilot.MODEL['model'],
        revision=pilot.MODEL['model_revision'],release=V2.name,max_gpus=4,excluded_gpus=[1,3],
        time=time.time(),pid=os.getpid(),prompt_hash=VERSION,thinking=False))


async def run():
    lock=(OUT/'client.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'run.finished').exists():return
    assert (PILOT/'pilot.finished').is_file() and (PILOT/'prior.sqlite').is_file()
    validation()
    stop=asyncio.Event()
    for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig,stop.set)
    total=Counter()
    n=0
    (OUT/'shards').mkdir(exist_ok=True)
    # Match the grouped writer's loopback transport. Idle connections can
    # expire while other requests in the same review batch are still running.
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0,force_close=True),
            timeout=aiohttp.ClientTimeout(total=7200,sock_connect=30)) as session:
        while total['provisional_tokens']<TARGET and not stop.is_set():
            path=OUT/'queue'/f'{n:04}.jsonl'
            if not path.with_suffix('.json').is_file():
                if (OUT/'queue/complete.json').exists():
                    assert orjson.loads((OUT/'queue/complete.json').read_bytes())['shards']==n
                    break
                receipt(n,'waiting for input shard',total)
                await asyncio.sleep(5)
                continue
            dest=OUT/'shards'/f'{n:04}'
            dest.mkdir(exist_ok=True)
            final=dest/'complete.json'
            if not final.exists():
                receipt(n,'drafting',total)
                xs=load(path)
                db=pilot.Ledger(dest/'ledger.sqlite')
                with closing(db.db):
                    if not await pilot.drive(xs,db,session,stop,folder=OUT,build_request=request):break
                    from v2_filter import reviews, finalize
                    receipt(n,'checking for copies',total)
                    jobs=await asyncio.to_thread(reviews,xs,db.done,dest)
                    receipt(n,'reviewing',total)
                    if not await pilot.drive(xs,db,session,stop,jobs,folder=OUT,build_request=request):break
                    receipt(n,'verifying shard',total)
                    finalize(xs,db,dest,TARGET-total['provisional_tokens'],VERSION)
                    del jobs
                del db,xs
            result=orjson.loads(final.read_bytes())
            assert result['prompt_hash']==VERSION and result['sha256']==digest(dest/'provisional.jsonl')
            total.update(result['counts'])
            n+=1
            receipt(n,'checkpoint',total)
    if stop.is_set():
        receipt(n,'paused',total)
        return
    reason='provisional target reached' if total['provisional_tokens']>=TARGET else 'input queue exhausted'
    receipt(n,reason,total)
    (OUT/'run.finished').write_text(reason+'\n')


if __name__=='__main__':
    os.umask(0o077)
    asyncio.run(run())
