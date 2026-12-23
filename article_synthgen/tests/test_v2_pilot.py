import asyncio
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v2_pilot as pilot
import v2_audit as audit


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.evidence='This is the fresh piece of evidence from a commenter'
        self.item=dict(id='branch-0', kind='branch',second=True,baseline=True,parts=[
            dict(meta=dict(fresh_chars=1000,canonical_id='p'),evidence=dict(body='This was the original body',
            comments=[dict(fresh=False,body='merely a parent for the discussion'),
                      dict(fresh=True,body=self.evidence)]))])
        self.brief=dict(brief='Examine the change in what this author expects.',kind='focused',
                        evidence=self.evidence,second='')

    def test_branch_requires_new_evidence_and_limits_thin_claims(self):
        for q in ['merely a parent for the discussion','This was the original body','fabricated quote']:
            self.assertFalse(pilot.valid_brief(self.item,dict(self.brief,evidence=q)))
        plan=dict(A=self.brief,B=dict(self.brief,evidence='fresh piece of evidence from a commenter'))
        self.assertEqual(len(list(pilot.accepted_briefs(self.item,plan,{}))),1)
        self.assertFalse(list(pilot.accepted_briefs(self.item,dict(A=self.brief),plan)))

    def test_compare_requires_both_sources(self):
        self.item['parts'].append(dict(evidence=dict(body='separate, independent evidence here indeed',comments=[])))
        b=dict(self.brief,kind='synthesis')
        self.assertFalse(pilot.valid_brief(self.item,b))
        self.assertTrue(pilot.valid_brief(self.item,dict(b,second='separate independent evidence here')))

    def test_writer_shares_prefix_and_disables_thinking(self):
        req=pilot.request(self.item,'write',self.brief)
        self.assertFalse(req['chat_template_kwargs']['enable_thinking'])
        self.assertTrue(req['messages'][1]['content'].startswith(pilot.evidence(self.item)))
        self.assertEqual(pilot.TARGET,4724997234)

    def test_skip_wrong_endpoints(self):
        with tempfile.TemporaryDirectory() as d,patch.object(pilot,'RUN',Path(d)):
            pilot.atomic('fleet.json',dict(timestamp=pilot.time.time(),endpoints={
                '0':'http://127.0.0.1:19340/v1','3':'http://127.0.0.1:19343/v1',
                '1':'http://127.0.0.1:19341/v1','4':'http://127.0.0.1:19240/v1'}))
            self.assertEqual(set(pilot.fleet()),{0})

    def test_resume_and_review_isolation(self):
        async def test():
            xs={self.item['id']:self.item}
            ledger=pilot.Ledger()
            calls=[]
            async def mock_send(session,url,stage,req):
                calls.append(stage)
                if stage=='plan':return {},dict(A=self.brief),None
                if stage=='review':return {},dict.fromkeys(pilot.CHECKS,True),None
                text='This accepted text documents one argument.'
                return {},dict(text=text,tokens=len(pilot.encoder().encode_ordinary(text))),None
            async def mock_metrics(*args):
                return dict(kv_cache_usage_perc=0,num_preemptions_total=0,num_requests_running=0,generation_tokens_total=0)
            stop=asyncio.Event()
            with patch.object(pilot,'fleet',return_value={0:'local'}),patch.object(pilot,'check_endpoint'),patch.object(
                    pilot,'metrics',mock_metrics),patch.object(pilot,'send',mock_send):
                self.assertTrue(await pilot.drive(xs,ledger,None,stop))
                self.assertCountEqual(calls,['plan','plan','write','baseline'])
                ledger.db.close()
                ledger=pilot.Ledger()
                self.assertTrue(await pilot.drive(xs,ledger,None,stop))
                self.assertEqual(len(calls),4)
                with patch.object(audit,'prior_candidates',return_value=[]):
                    (pilot.RUN/'prior.sqlite').touch()
                    jobs=audit.prepare(xs,ledger)
                self.assertTrue(await pilot.drive(xs,ledger,None,stop,jobs))
                with patch.object(audit,'overlaps',return_value=False):audit.finish(xs,ledger)
                summary=json.loads((pilot.RUN/'pilot_summary.json').read_text())
                self.assertEqual(summary['provisional'],1)
                self.assertEqual(summary['training_tokens'],0)
                self.assertEqual(summary['blind_sample'],1)
                ledger.db.close()
        with tempfile.TemporaryDirectory() as d,patch.object(pilot,'RUN',Path(d)),patch.object(audit,'RUN',Path(d)):
            asyncio.run(test())


if __name__=='__main__':
    unittest.main()
