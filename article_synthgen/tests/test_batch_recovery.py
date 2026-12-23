"""Exercise the two crash windows where a batch or its exported rows could be duplicated."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import batch_plan
import generate_batches as batch


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        exports = {k:root/(k+'.jsonl') for k in ('article','dialogue')}
        for mod in (batch,batch_plan):
            p=patch.object(mod,'EXPORT',exports)
            p.start()
            self.addCleanup(p.stop)
        p=patch.object(batch,'path',lambda source,kind,rank:root/'samples'/source/kind/(str(rank)+'.json'))
        p.start()
        self.addCleanup(p.stop)
        self.db=sqlite3.connect(':memory:')
        self.db.row_factory=sqlite3.Row
        self.addCleanup(self.db.close)
        self.config=json.loads((batch.ROOT/'configs/config.json').read_text())
        self.config['run'].update(target_pretrain_docs=0,target_sft_docs=0,model='deepseek/deepseek-v4.1-flash-1017')
        self.config['run']['dialogue_source_weights']={}
        self.config['batch']['pilot_per_model']=0
        batch_plan.prepare(self.db,self.config)
        model=self.config['run']['model']
        for rank in range(1,4):
            row=dict(source='src',rank=rank,record_id=str(rank),category='nonfiction')
            self.db.execute('INSERT INTO jobs(uid,kind,source,rank,record,model,provider,effort,data) VALUES(?,?,?,?,?,?,?,?,?)',
                    (str(rank),'article','src',rank,str(rank),model,'sail-research','low',json.dumps(row)))
        self.db.commit()
        self.token=batch.reserve(self.db,self.config['batch'],False,3)
        self.info=dict(id='b1',model=batch.CANONICAL[model],provider='Sail Research',status='completed',
                       request_counts=dict(total=3,completed=2,failed=1))
        self.results=[]
        for rank in [2,1]:
            body=dict(model=model,provider='Sail Research',choices=[dict(finish_reason='stop',message={'content':'{"text":"ok"}'})])
            self.results.append(dict(custom_id=batch.cid(self.token,rank),response=dict(status_code=200,body=body)))

    def test_ambiguous_post_and_partial_results(self):
        self.db.execute("UPDATE batches SET state='submitting'")
        row=self.db.execute('SELECT * FROM batches').fetchone()
        with patch.object(batch,'api',AsyncMock(side_effect=[{'data':[self.info],'has_more':False},{'data':self.results[:1]}])) as api:
            asyncio.run(batch.reconcile(self.db,None,[row]))
            self.assertTrue(all(c.args[1]=='GET' for c in api.await_args_list))
        row=self.db.execute('SELECT * FROM batches').fetchone()
        self.assertEqual(row['remote'],'b1')
        with patch.object(batch,'api',AsyncMock(side_effect=[self.info,
                   {'data':self.results[:1],'has_more':True,'next_cursor':'page2'},
                   {'data':self.results[1:],'has_more':False}])):
            asyncio.run(batch.collect(self.db,None,row))
        self.assertIsNone(batch.reserve(self.db,self.config['batch'],False,3))
        with patch.object(batch,'snapshot') as snapshot,patch.object(batch,'read_key_file',return_value='test'),patch.object(batch,'api',AsyncMock()) as api:
            asyncio.run(batch.run(self.db,self.config,False))
            api.assert_not_awaited()
            snapshot.assert_called_once()
        self.assertEqual(len(batch.EXPORT['article'].read_text().splitlines()),2)

    def test_account_handoff_keeps_submits_and_receipts_on_their_own_accounts(self):
        self.db.execute("UPDATE jobs SET pilot=1")
        self.db.execute("UPDATE batches SET account='mwdf',state='accepted',remote='old-id'")
        model=self.config['run']['model']
        for token,state,account in [('new-id','accepted','lwsynthgen'),('uncertain-old','submitting','mwdf'),
                                    ('uncertain-new','submitting','lwsynthgen')]:
            self.db.execute("INSERT INTO batches(token,model,provider,created,state,account) VALUES(?,?,?,0,?,?)",
                            (token,model,'sail-research',state,account))

        @asynccontextmanager
        async def sessions(accounts):
            self.assertEqual(accounts,{'mwdf','lwsynthgen'})
            yield {'mwdf':'old-session','lwsynthgen':'new-session'}

        with patch.object(batch,'account_sessions',sessions), patch.object(batch,'snapshot'), \
             patch.object(batch,'collect',AsyncMock(return_value=False)) as collect, \
             patch.object(batch,'reconcile',AsyncMock()) as reconcile, \
             patch.object(batch,'fill_slots',AsyncMock(return_value=1)) as fill:
            asyncio.run(batch.run(self.db,self.config,True))
        self.assertEqual({(c.args[1],c.args[2]['token']) for c in collect.await_args_list},
                         {('old-session',self.token),('new-session','new-id')})
        self.assertEqual({(c.args[1],b['token']) for c in reconcile.await_args_list for b in c.args[2]},
                         {('old-session','uncertain-old'),('new-session','uncertain-new')})
        self.assertEqual(fill.await_args.args[1],'new-session')

    def test_migrate_historical_batches_to_old_account(self):
        with sqlite3.connect(':memory:') as db:
            db.execute("CREATE TABLE batches(token TEXT)")
            db.execute("INSERT INTO batches VALUES('older-token')")
            batch_plan.migrate_batch_accounts(db)
            batch_plan.migrate_batch_accounts(db)
            self.assertEqual(db.execute('SELECT account FROM batches').fetchone(),('mwdf',))
        self.assertEqual(self.db.execute('SELECT account FROM batches').fetchone()[0],'lwsynthgen')

    def test_backoff_defers_prepared_work_then_probes_once(self):
        cfg = self.config['batch']
        cfg['backoff_until'] = float('inf')
        active = self.db.execute('SELECT * FROM batches').fetchall()
        with patch.object(batch,'submit',AsyncMock(return_value=False)) as submit:
            asyncio.run(batch.fill_slots(self.db,None,self.config,False,active,1))
            submit.assert_not_awaited()
            cfg['backoff_until'] = 0
            self.assertEqual(asyncio.run(batch.fill_slots(self.db,None,self.config,False,active,1)),1)
            submit.assert_awaited_once()

    def test_previous_failure_in_prepared_batch_is_not_submitted(self):
        self.db.execute("UPDATE jobs SET tries=1,error='invalid output' WHERE rank=1")
        with patch.object(batch,'api',AsyncMock()) as api:
            asyncio.run(batch.submit(self.db,None,self.token,self.config))
            api.assert_not_awaited()
        replacement=batch.reserve(self.db,self.config['batch'],False,3)
        self.assertEqual([r['rank'] for r in batch.rows(self.db,replacement)],[2,3])

    def test_drain_cancels_provider_work_without_submitting_generations(self):
        batch.attach(self.db,self.token,'b1')
        cancelled=False
        async def provider(session,method,suffix,**kwargs):
            nonlocal cancelled
            if method=='POST':
                self.assertEqual(suffix,'/b1/cancel')
                cancelled=True
            else:
                self.assertEqual((method,suffix),('GET','/b1'))
            return dict(self.info,status='cancelled' if cancelled else 'in_progress',
                        results=None,request_counts=dict(total=3,completed=0,failed=0))
        with patch.object(batch,'read_key_file',return_value='test'),patch.object(batch,'api',side_effect=provider),patch.object(batch,'snapshot'):
            asyncio.run(batch.drain(self.db,self.config,0))
        self.assertTrue(cancelled)
        self.assertIsNone(batch.reserve(self.db,self.config['batch'],False,3))
        self.assertEqual(self.db.execute('SELECT state FROM batches').fetchone()[0],'imported')

    def test_local_write_failure_replays_without_duplicate(self):
        batch.attach(self.db,self.token,'b1')
        row=self.db.execute('SELECT * FROM batches').fetchone()
        def fail_second(dest,value):
            if value['rank']==2:
                raise OSError('simulated disk error')
            batch_plan.save(dest,value)
        info=dict(self.info,results=self.results,request_counts=dict(total=3,completed=2,failed=0))
        with patch.object(batch,'api',AsyncMock(return_value=info)),patch.object(batch,'save',fail_second):
            with self.assertRaises(OSError):
                asyncio.run(batch.collect(self.db,None,row))
        self.assertEqual(batch.EXPORT['article'].stat().st_size,0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM jobs WHERE chars IS NOT NULL').fetchone()[0],0)
        with patch.object(batch,'api',AsyncMock(return_value=info)):
            asyncio.run(batch.collect(self.db,None,row))
        self.assertEqual(len(batch.EXPORT['article'].read_text().splitlines()),2)


if __name__=='__main__':
    unittest.main()
