"""Check the four-replica continuation with no network or production writes."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v2_continue as run
import v2_pilot as pilot
import v2_filter as vf


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.x=dict(id='s',kind='document',parts=[dict(meta=dict(
            canonical_id='parent',candidate_id='fresh',source='source',held_out=False,
            fresh_chars=2000),evidence=dict(title='A title',body='Evidence can be assessed in context.',comments=[]))])
        self.brief=dict(kind='focused',brief='Ask what the experiment could actually measure.',
                        evidence='Evidence can be assessed in context',second='')
        self.body='A complete title\n\n'+'Here is a sufficiently long complete sentence. '*30
        self.body=self.body.strip()
        self.raw=dict(model=pilot.CFG['model'],id='test',usage=dict(completion_tokens=230),
                      choices=[dict(finish_reason='stop',message=dict(content=json.dumps(dict(text=self.body))))])

    def test_continuation_sample_pins_source_and_data(self):
        src=self.root/'0000.jsonl'
        for held in [False,True]:
            self.x['parts'][0]['meta']['held_out']=held
            src.write_text(json.dumps(self.x)+'\n')
            run.save(src.with_suffix('.json'),dict(release=run.V2.name,sha256=run.digest(src),rows=1,target=run.TARGET))
            if held:
                with self.assertRaises(AssertionError):run.load(src)
            else:
                self.assertEqual(run.load(src),{'s':self.x})
                src.write_text('changed')
                with self.assertRaises(AssertionError):run.load(src)

    def test_four_replicas_keep_mwdf_out_and_thinking_off(self):
        import time
        run.save(self.root/'fleet.json',dict(timestamp=time.time(),endpoints={
            str(k):f'http://127.0.0.1:{19340+k}/v1' for k in range(1,7)}))
        self.assertEqual(set(pilot.fleet(self.root)),{2,4,5,6})
        for stage in ['plan','write','review']:
            r=run.request(self.x,stage,self.brief if stage=='write' else {})
            self.assertFalse(r['chat_template_kwargs']['enable_thinking'])
            self.assertEqual(r['messages'][0]['content'],run.PROMPTS[stage])

    def test_replay_without_reexport_or_cross_shard_duplicate(self):
        xs={'s':self.x}
        dest=self.root/'0000'
        dest.mkdir()
        p=dest/'ledger.sqlite'
        db=pilot.Ledger(p)
        req=run.request(self.x,'write',self.brief)
        entries=[('s/plan','plan',dict(A=self.brief)),('s/plan/A','write',pilot.decode('write',self.raw)),
                 ('s/plan/A/review','review',dict.fromkeys(pilot.CHECKS,True))]
        for key,stage,result in entries:
            db.begin(key,'s',stage,2,req)
            db.finish(key,stage,self.raw,result,None)
        db.db.close()
        db=pilot.Ledger(p)
        self.addCleanup(db.db.close)
        with patch.object(vf,'OUT',self.root),patch.object(vf,'load_sample',return_value={}),patch.object(
                vf,'PILOT',self.root),patch.object(vf.audit,'prior_candidates',return_value=[]):
            (self.root/'inputs.jsonl').touch()
            con=sqlite3.connect(self.root/'pilot.sqlite')
            con.execute('create table attempts(id,sample,result,stage)')
            con.close()
            self.assertEqual(len(vf.reviews(xs,db.done,dest)),1)
            for _ in range(2):
                vf.finalize(xs,db,dest,1,run.VERSION)
                result=json.loads((dest/'complete.json').read_text())
                self.assertEqual(result['training_tokens'],0)
                self.assertEqual(result['counts']['provisional'],1)
                self.assertEqual(result['counts']['provisional_tokens'],len(pilot.encoder().encode_ordinary(self.body)))
            nxt=self.root/'0001'
            nxt.mkdir()
            self.assertFalse(vf.reviews(xs,db.done,nxt))
            self.assertIn('s/plan/A',json.loads((nxt/'copy_rejections.json').read_text()))


if __name__=='__main__':
    unittest.main()
