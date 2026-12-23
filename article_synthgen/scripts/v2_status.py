"""Manual progress and readback of the V2 pilot or four-GPU continuation."""
import argparse
from collections import Counter
import json
import sqlite3
import time

import orjson

from v2_pilot import RUN, TARGET, decode, load_sample, request, accepted_briefs


def report(verify=False,continuation=False):
    folder=RUN
    ledger=folder/'pilot.sqlite'
    make_request=request
    sample=load_sample
    if continuation:
        from v2_continue import OUT as folder, request as make_request, load
        current=orjson.loads((folder/'run.json').read_bytes())
        shard=f"{current['shard']:04}"
        ledger=folder/'shards'/shard/'ledger.sqlite'
        if not ledger.is_file():return current
        sample=lambda:load(folder/'queue'/(shard+'.jsonl'))
    status=orjson.loads((folder/'status.json').read_bytes())
    fleet=orjson.loads((folder/'fleet.json').read_bytes())
    conn=sqlite3.connect(f'file:{ledger}?mode=ro',uri=True)
    conn.row_factory=sqlite3.Row
    conn.execute('BEGIN')
    groups=[dict(r) for r in conn.execute('''
        SELECT gpu,stage,count(*) AS started,count(finished) AS finished,count(error) AS errors
        FROM attempts GROUP BY gpu,stage ORDER BY gpu,stage''')]
    total=Counter()
    models=set()
    xs=sample() if verify else {}
    plans={r['id']:orjson.loads(r['result']) for r in conn.execute(
        "SELECT id,result FROM attempts WHERE stage='plan' AND result IS NOT NULL")} if verify else {}
    for r in conn.execute("SELECT * FROM attempts WHERE stage IN ('write','baseline') AND result IS NOT NULL"):
        data=orjson.loads(r['result'])
        total[r['stage']]+=data['tokens']
        if verify:
            body=orjson.loads(r['response'])
            assert decode(r['stage'],body)==data
            assert body['id'] not in models
            models.add(body['id'])
            sid=r['sample']
            brief=None
            if r['stage']=='write':
                key,slot=r['id'].rsplit('/',1)
                prior=plans[sid+'/plan'] if key.endswith('/again') else {}
                brief=dict(accepted_briefs(xs[sid],plans[key],prior))[slot]
            assert orjson.loads(r['request'])==make_request(xs[sid],r['stage'],brief)
    conn.close()
    return dict(run=current if continuation else 'pilot',phase=status['phase'],target=TARGET,active_gpus=list(fleet['endpoints']),
                fleet_age_seconds=round(time.time()-fleet['timestamp']),jobs=groups,
                provisional_draft_tokens=total['write'],control_tokens=total['baseline'],
                verified_drafts=len(models) if verify else None,replicas=status.get('replicas',{}))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    args.add_argument('--continue-run',action='store_true')
    options=args.parse_args()
    print(json.dumps(report(options.verify,options.continue_run),indent=2))
