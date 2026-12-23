"""Run the six-replica dispatcher on fake inputs, without network or production writes."""
import asyncio
from collections import Counter
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v2_36 as run


class DispatchTest(IsolatedAsyncioTestCase):
    async def test_shared_ledger(self):
        self.assertEqual(run.GPUS,(2,3,4,5,6,7))
        async def fake_request(session,url,row,local,model):
            return 'saved', url
        pending={}
        loads=dict.fromkeys(run.GPUS,0)
        slots=dict.fromkeys(run.GPUS,256)
        ids=iter(range(2000))
        store=SimpleNamespace(tokens=0,reserve=lambda room:[
            (n,dict(record_id=n//8)) for n in (next(ids) for _ in range(room//8*8))])
        with patch.object(run,'request',fake_request):
            run.dispatch(store,None,slots,loads,pending)
            self.assertEqual(loads,slots)
            self.assertEqual(len({v[0] for v in pending.values()}),1536)
            self.assertEqual(len({(cid,g) for _,cid,g in pending.values()}),192)
            self.assertEqual(Counter(g for _,_,g in pending.values()),slots)
            await asyncio.gather(*pending)
            for task,(_,_,g) in pending.items():
                self.assertEqual(task.result(),('saved',run.URLS[g]))
            store.tokens=run.TARGET-1
            loads=dict.fromkeys(run.GPUS,0)
            pending={}
            run.dispatch(store,None,slots,loads,pending)
            self.assertEqual(len(pending),8)
            await asyncio.gather(*pending)
