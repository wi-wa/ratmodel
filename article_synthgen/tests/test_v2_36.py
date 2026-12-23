"""Exercise the 36-visit run without touching live jobs, outputs or model endpoints."""
from contextlib import ExitStack
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import orjson as j

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v2_36_ledger as ledger


class ProductionTest(unittest.TestCase):
    def setUp(self):
        context = ExitStack()
        self.addCleanup(context.close)
        self.root = Path(context.enter_context(tempfile.TemporaryDirectory()))
        (self.root/'inputs').mkdir()
        self.index = {'news':[]}
        with (self.root/'inputs'/'news.jsonl').open('wb') as f:
            for cid in ('one','two'):
                payload = j.dumps(dict(record_id=cid,source='news',comment_ids=[],user_input=cid))
                self.index['news'].append((cid,f.tell(),len(payload)))
                f.write(payload)
        prior = sqlite3.connect(self.root/'prior.sqlite')
        prior.execute('CREATE TABLE old(digest BLOB)')
        prior.close()
        context.enter_context(patch.multiple(ledger,EXPECTED=2,PILOT=self.root,
            manifest=lambda root:('test',self.index),overlaps=lambda t:False,
            encoder=lambda:type('Encoder',(),{'encode_ordinary':str.split})))

    def store(self):
        return ledger.Store(self.root)

    @staticmethod
    def result(job,row):
        doc = dict(row,text=f'finished article {job}',provider_message_id=f'job-{job}',
                   usage={'completion_tokens':3})
        return job,row['record_id'],'saved',doc

    def test_groups_and_cap(self):
        with self.store() as db:
            batches = []
            while db.queue:
                jobs = db.reserve(16)
                self.assertLessEqual(len(jobs),16)
                self.assertLessEqual(max(db.active.values()),8)
                batches.append(len(jobs))
                db.finish([self.result(*pair) for pair in jobs])
            self.assertEqual(batches,[16,16,16,16,8])
            self.assertEqual(db.saved,72)
            self.assertEqual(db.tokens,216)
        with self.store() as db:
            self.assertFalse(db.queue)
            self.assertEqual(len((self.root/'pretrain.jsonl').read_bytes().splitlines()),72)

    def test_failed_attempt_gets_a_new_id_and_refusal_retires_parent(self):
        with self.store() as db:
            jobs = db.reserve(16)
            failed = [(job,row['record_id'],'failed',ledger.REFUSAL if i>=8 else 'too short')
                      for i,(job,row) in enumerate(jobs)]
            db.finish(failed)
            jobs = db.reserve(16)
            self.assertEqual([row['generation_idx'] for _,row in jobs],list(range(9,17)))
            self.assertTrue(all(row['record_id']=='one' for _,row in jobs))

    def test_stop_at_first_finished_article_crossing_target(self):
        with patch.object(ledger,'TARGET',5),self.store() as db:
            db.finish([self.result(*pair) for pair in db.reserve(8)])
            self.assertEqual((db.saved,db.tokens),(2,6))
            self.assertEqual(db.errors['Target already reached'],6)

    def test_recover_incomplete_export_and_open_jobs(self):
        with self.store() as db:
            jobs = db.reserve(8)
            with patch.object(db,'flush'):
                db.finish([self.result(*pair) for pair in reversed(jobs[:4])])
            rows = db.db.execute('SELECT line FROM jobs JOIN outbox ON job=id ORDER BY pos')
            lines = [r[0] for r in rows]
            db.export.write(lines[0]+lines[1][:15])
        with self.store() as db:
            self.assertEqual((self.root/'pretrain.jsonl').read_bytes(),b''.join(lines))
            self.assertEqual((db.saved,db.tokens),(4,12))
            self.assertEqual(sum(db.errors.values()),4)
            self.assertEqual(db.db.execute('SELECT count(*) FROM outbox').fetchone()[0],0)
            self.assertEqual(len(list((self.root/'samples').rglob('*.json'))),4)

    def test_duplicate_text_only_saved_once(self):
        with self.store() as db:
            rows = [self.result(*pair) for pair in db.reserve(8)]
            rows[1][3]['text'] = rows[0][3]['text']
            db.finish(rows)
            self.assertEqual(db.saved,7)
            self.assertEqual(db.errors['Exact duplicate'],1)


if __name__=='__main__':
    unittest.main()
