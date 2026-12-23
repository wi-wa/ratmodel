import asyncio
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import article_rotation
import batch_plan
import generate_articles
import qwen_articles as q
from qwen_visit_groups import replica_for
import start_qwen_articles as launcher


class QwenArticlesTest(unittest.TestCase):
    def setUp(self):
        self.text = 'A title\n\n' + 'This is a complete, reasonably long explanatory sentence. ' * 22
        self.cfg = json.loads((batch_plan.ROOT/'configs/config.json').read_bytes())
        self.run = dict(self.cfg['run'],model='Qwen/Qwen4-35B-A3B-FP8',model_revision='revision',effort_level='off',
                        corpus_mode='local_qwen_articles',target_pretrain_docs=3,
                        exhaust_article_rotation=False,dialogue_source_weights={'a':2,'b':2})
        self.local = dict(self.cfg['local_articles'],model='qwen4-local')

    def test_complete_and_truncated_endings(self):
        def check(text):
            return q.complete_article(json.dumps({'text':text}))['text']
        for ending in ('.', '.”', '!”', '?*', '. [12]', '. [^a]', '.” [13]', '.)',
                       '.\n\n```json\n{"example":1}\n```'):
            check(self.text+'A conclusion'+ending)
        for ending in (' because',' the next',' such as.', '...', '—', ':', ',','\n# Next section'):
            with self.subTest(ending=ending), self.assertRaises(ValueError):
                check(self.text+'This breaks here'+ending)
        for bad in ('A title', '# '+'Title '*300, json.dumps({'title':'Heading','body':''})):
            with self.assertRaises(ValueError):
                check(bad)

    def test_transport_and_provenance(self):
        row=dict(system_prompt='system',user_input='source',source='a',record_id='4',rank=1)
        body=q.payload(row,self.local,self.run)
        self.assertEqual(body['messages'],[dict(role='system',content='system'),dict(role='user',content='source')])
        self.assertEqual((body['temperature'],body['top_p'],body['top_k'],body['max_tokens']),(1.0,.95,20,32000))
        self.assertFalse(body['chat_template_kwargs']['enable_thinking'])
        raw=dict(model='qwen4-local',id='local-1',usage={'completion_tokens':500},
                 choices=[dict(finish_reason='stop',message={'content':json.dumps({'text':self.text})})])
        doc=q.article(row,raw,self.local,self.run)
        self.assertEqual((doc['model'],doc['model_revision'],doc['reasoning_mode']),(self.run['model'],'revision','off'))
        for reason in ('length','content_filter'):
            raw['choices'][0]['finish_reason']=reason
            with self.assertRaises(ValueError):
                q.article(row,raw,self.local,self.run)

    def test_continuous_refill_does_not_wait_for_the_other_request(self):
        async def exercise():
            cfg=dict(self.local,concurrency=2,request_timeout=20)
            cfg.pop('replica_urls',None)
            store=Mock(run=self.run,saved=0,target=3,queue=[1,2,3],active={},
                       groups={'a':{'article':{}}},last_snapshot=0)
            def claim(count):
                items=store.queue[:count];del store.queue[:count]
                for j in items:store.active[j]='a'
                return [(j,{'rank':j}) for j in items]
            store.claim_many.side_effect=claim
            refill=asyncio.Event();start_order=[]
            async def respond(session,base,row,cfg,run):
                j=row['rank'];start_order.append(j)
                if j==1:await asyncio.wait_for(refill.wait(),3)
                if j==3:refill.set()
                return 'saved',dict(source='a',rank=j,text='complete.',usage={'completion_tokens':2})
            with patch.object(q,'wait_for_servers',AsyncMock()),patch.object(q,'archive_summary'),patch.object(q,'save'),patch.object(q,'request',respond):
                await q.generate(store,cfg)
            self.assertEqual(start_order,[1,2,3])
            self.assertEqual(store.saved,3)
        asyncio.run(exercise())

    def test_one_command_recreates_only_missing_or_exited_jobs(self):
        listing = ('birget  qwen4-articles-g1 running (bash)\n'
                   'birget  qwen4-articles-g2 exited 1\n'
                   'birget  qwen4-articles-g3 running (bash)\n'
                   'birget  qwen4-articles-947620 exited 1\n')
        config = dict(self.cfg, run=self.run)
        with patch.object(Path,'read_bytes',return_value=json.dumps(config).encode()), patch.object(
                sys,'argv',['launcher']),patch.object(launcher,'run',return_value=Mock(stdout=listing)) as calls:
            launcher.main()
        started=[c.args[2] for c in calls.call_args_list if c.args[:2]==('arun','start')]
        removed=[c.args[2] for c in calls.call_args_list if c.args[:2]==('arun','kill')]
        self.assertEqual(started,['qwen4-articles-g2','qwen4-articles-g4','qwen4-api','qwen4-articles-947620'])
        self.assertEqual(removed,['qwen4-articles-g2','qwen4-articles-947620'])

    def test_gateway_rejection_releases_only_unadmitted_work(self):
        row={'system_prompt':'x','user_input':'y'}
        from contextlib import nullcontext
        response=AsyncMock(status=503);response.text.return_value='workers are starting'
        session=Mock();session.post.return_value=nullcontext(response)
        result=asyncio.run(q.request(session,'http://127.0.0.1:19240/v1',row,self.local,self.run))
        self.assertEqual(result[0],'unadmitted')
        session.post.assert_called_once()

    def test_interrupted_post_is_attempted_once_and_uses_worker_health(self):
        row={'system_prompt':'s','user_input':'u'}
        for healthy in (True,False):
            client=Mock()
            client.post.side_effect=q.aiohttp.ServerDisconnectedError()
            probe=AsyncMock(side_effect=None if healthy else q.aiohttp.ClientConnectionError())
            with patch.object(q,'check_endpoint',probe):
                result=asyncio.run(q.request(client,'http://127.0.0.1:19243/v1',row,self.local,self.run))
            self.assertEqual(result[0],'failed' if healthy else 'halt')
            self.assertIn('19243',result[1])
            client.post.assert_called_once()
            probe.assert_awaited_once()

    def article_store(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);root=Path(tmp.name)
        (root/'prompts').symlink_to(batch_plan.ROOT/'prompts',target_is_directory=True)
        (root/'raw_data').mkdir()
        for source in ('a','b'):
            (root/'raw_data'/f'{source}.jsonl').write_text(json.dumps(dict(
                id='r',title='Source',body=self.text,metadata={},comments=[]))+'\n')
        out=root/'out';exports={k:out/(k+'.jsonl') for k in batch_plan.KINDS}
        self.enterContext(patch.multiple(batch_plan,ROOT=root,OUT=out,EXPORT=exports))
        self.enterContext(patch.object(article_rotation,'ROOT',root))
        self.enterContext(patch.object(generate_articles,'OUT',out))
        db=sqlite3.connect(':memory:');self.addCleanup(db.close);db.row_factory=sqlite3.Row
        cfg=dict(self.cfg,run=dict(self.run,target_pretrain_docs=0,target_sft_docs=0),batch=dict(self.cfg['batch'],pilot_per_model=0))
        batch_plan.prepare(db,cfg)
        return db, exports

    def test_unpaired_surrogates_fail_only_their_visit(self):
        db, exports = self.article_store()
        run = dict(self.run,target_pretrain_docs=4)
        cfg = dict(self.local,concurrency=4,visit_group_size=2,replica_urls=['http://127.0.0.1:19241/v1'])
        out = exports['article'].parent
        self.enterContext(patch.multiple(q,OUT=out,STORE=out,EXPORT=exports))
        self.enterContext(patch.object(q,'archive_summary'))
        self.enterContext(patch.object(q,'wait_for_servers',AsyncMock()))
        attempts = []
        async def respond(session,base,row,cfg,run):
            visit = (row['source'],row['generation_idx'])
            attempts.append(visit)
            symbol = chr(0xdf34) if visit==('a',1) else '🌴'
            usage = {'completion_tokens':320}
            if visit==('b',2):
                usage['label'] = chr(0xd800)
            content = json.dumps({'text':self.text+symbol+'.'},ensure_ascii=True)
            body = dict(model='qwen4-local',id=str(visit),usage=usage,
                        choices=[dict(finish_reason='stop',message={'content':content})])
            return 'saved',q.article(row,body,cfg,run)
        self.enterContext(patch.object(q,'request',respond))
        with exports['article'].open('r+b') as export:
            store = q.QwenCorpus(db,export,run)
            asyncio.run(q.generate(store,cfg))
            self.assertEqual(store.saved,4)
            self.assertEqual(q.QwenCorpus(db,export,run).saved,4)
        self.assertCountEqual(attempts,[(s,i) for s in ('a','b') for i in (1,2,3)])
        error = 'Article sample contains an unpaired Unicode surrogate'
        rejected = db.execute('SELECT source,rank,tries,chars FROM jobs WHERE error=?',(error,)).fetchall()
        self.assertEqual(len(rejected),2)
        for source,rank,tries,chars in rejected:
            self.assertEqual((tries,chars),(1,None))
            self.assertFalse(batch_plan.path(source,'article',rank).exists())
        data = exports['article'].read_bytes()
        boundary = db.execute("SELECT value FROM meta WHERE key='article'").fetchone()[0]
        self.assertEqual(len(data),int(boundary))
        saved = set()
        for line in data.splitlines(keepends=True):
            doc = json.loads(line)
            saved.add((doc['source'],doc['generation_idx']))
            self.assertIn('🌴'.encode(),line)
            self.assertEqual(line,batch_plan.path(doc['source'],'article',doc['rank']).read_bytes())
        self.assertCountEqual(saved,[('a',2),('a',3),('b',1),('b',3)])
        self.assertEqual(data.count(b'\n'),4)
        self.assertEqual(json.loads((out/'qwen-run.json').read_bytes())['events']['failed'],2)

    def test_recover_durable_file_and_never_repeat_unknown_dispatch(self):
        db, exports = self.article_store()
        with exports['article'].open('r+b') as export:
            store=q.QwenCorpus(db,export,self.run)
            self.assertEqual(store.queue.projected_counts(3),{'a':2,'b':1})
            a,b=store.claim_many(2)
            raw=dict(id='local-sample',model='qwen4-local',choices=[{'finish_reason':'stop','message':{'content':json.dumps({'text':self.text})}}],usage={'completion_tokens':320})
            first=q.article(a[1],raw,self.local,self.run)
            for row in [first]:
                dest=batch_plan.path(row['source'],'article',row['rank']);q.save(dest,row)
            export.write(b'partial export tail');export.flush()
            resumed=q.QwenCorpus(db,export,self.run)
            self.assertEqual(resumed.saved,1)
            self.assertEqual(json.loads(exports['article'].read_bytes()),first)
            self.assertEqual(db.execute('SELECT tries,error FROM jobs WHERE id=?',(b[0],)).fetchone()['tries'],1)
            self.assertNotIn(b[0],[jid for jid,_ in resumed.queue])
            self.assertEqual(len(resumed.queue),3)
            self.assertEqual(len(set(j for j,_ in resumed.queue)),3)
            reopened=q.QwenCorpus(db,export,self.run)
            self.assertEqual(list(reopened.queue),list(resumed.queue))
            self.assertEqual(exports['article'].read_text().count('\n'),1)

    def test_exhaust_run_resumes_after_refusal_at_original_target(self):
        db, exports = self.article_store()
        run = dict(self.run, target_pretrain_docs=4)
        out = exports['article'].parent
        self.enterContext(patch.multiple(q, OUT=out, STORE=out, EXPORT=exports))
        self.enterContext(patch.object(q, 'archive_summary'))
        self.enterContext(patch.object(q, 'wait_for_servers', AsyncMock()))
        cfg = dict(self.local, replica_urls=[f'http://127.0.0.1:{19241+i}/v1' for i in range(6)],
                   visit_group_size=2, concurrency=24)
        asked = []
        async def respond(session, endpoint, row, cfg, run):
            asked.append((row['source'], row['generation_idx']))
            self.assertEqual(endpoint, cfg['replica_urls'][replica_for(row['source'], row['record_id'], 6)])
            reply = dict(id=str(asked[-1]), model=cfg['model'], usage={'completion_tokens':10},
                         choices=[dict(finish_reason='stop',message=dict(content=json.dumps({'text':self.text})))])
            return 'saved', q.article(row, reply, cfg, run)
        self.enterContext(patch.object(q, 'request', respond))
        with exports['article'].open('r+b') as export:
            store = q.QwenCorpus(db, export, run)
            job, _ = store.claim_many(1)[0]
            store.active.pop(job)
            store.failed(job, article_rotation.REFUSAL)
            run['exhaust_article_rotation'] = True
            for _ in range(2):
                resumed = q.QwenCorpus(db, export, run)
                asyncio.run(q.generate(resumed, cfg))
                self.assertEqual((resumed.saved, len(resumed.queue)), (2, 0))
                self.assertEqual(json.loads((out/'qwen-run.json').read_bytes())['state'], 'Eligible records exhausted')
            self.assertCountEqual(asked, [('b', 1), ('b', 2)])
            self.assertEqual(exports['article'].read_bytes().count(b'\n'), 2)


if __name__=='__main__':
    unittest.main()
