"""Exercise the batch planner against a small corpus and an existing weighted checkpoint."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import batch_plan as plan
import article_rotation
from generate_corpus import digest


class SourceRotationTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((plan.ROOT / 'configs/config.json').read_text())
        self.config['run']['exhaust_article_rotation'] = False
        self.config['run']['dialogue_source_weights'] = {'b': 2}
        self.config['batch']['pilot_per_model'] = 0
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / 'prompts').symlink_to(plan.ROOT / 'prompts', target_is_directory=True)
        (root / 'raw_data').mkdir()
        for source, size in [('a', 10), ('b', 2)]:
            ids = sorted(range(size), key=lambda i: digest('paired-corpus-v1', source, str(i)))
            with (root / 'raw_data' / (source + '.jsonl')).open('w') as f:
                for i, raw_id in enumerate(ids, 1):
                    row = dict(id=str(raw_id), title=f'{source}{i}', body='A test paragraph. ' * 50,
                               comments=[], metadata={})
                    f.write(json.dumps(row) + '\n')
        out = root / 'outputs'
        exports = {k:out / (k+'.jsonl') for k in plan.KINDS}
        self.enterContext(patch.multiple(plan, ROOT=root, OUT=out, EXPORT=exports))
        self.enterContext(patch.object(article_rotation, 'ROOT', root))
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)

    def extend(self, articles, dialogues):
        self.config['run'].update(target_pretrain_docs=articles, target_sft_docs=dialogues)
        plan.prepare(self.db, self.config)

    def visits(self, kind):
        return self.db.execute('SELECT rank,json_extract(data,\'$.title\'),json_extract(data,\'$.generation_idx\') '
                               'FROM jobs WHERE kind=? ORDER BY id', (kind,)).fetchall()

    def test_a10_b2_and_resume_mid_round(self):
        self.extend(3, 3)
        self.assertEqual([r[1] for r in self.visits('article')], ['a1','b1','a2'])
        self.extend(7, 7)
        self.extend(14, 14)
        self.extend(14, 14)
        expected = [('a1',1),('b1',1),('a2',1),('b2',1),('a3',1),('b1',2),('a4',1),('b2',2)]
        expected += [(f'a{i}',1) for i in range(5,11)]
        articles = self.visits('article')
        self.assertEqual([r[1:] for r in articles], expected)
        self.assertEqual(self.visits('dialogue'), articles)
        kinds = [r[0] for r in self.db.execute('SELECT kind FROM jobs ORDER BY id')]
        self.assertEqual(kinds, list(plan.KINDS) * len(expected))

    def test_continue_from_old_burst_and_preserve_skipped_slots(self):
        self.extend(2, 2)  # A1, B1
        # The old planner put B1's second generation immediately after its first.
        for kind in plan.KINDS:
            (payload,) = self.db.execute("SELECT data FROM jobs WHERE source='b' AND kind=?", (kind,)).fetchone()
            r = json.loads(payload)
            r.update(rank=2, generation_idx=2, comment_ids=['historical-chain'])
            self.db.execute('INSERT INTO jobs(uid,kind,source,rank,record,model,data,tries,error) '
                            'VALUES(?,?,?,?,?,?,?,?,?)', (plan.identity(r,kind),kind,'b',2,
                            r['record_id'],'historical',json.dumps(r),1,'skipped'))
        self.db.execute("DELETE FROM meta WHERE key='last_visit_source'")
        self.db.commit()
        self.extend(8, 8)
        self.assertEqual([r[1:] for r in self.visits('article')],
                         [('a1',1),('b1',1),('b1',2),('a2',1),('b2',1),('a3',1),('b2',2),('a4',1)])
        self.assertEqual(self.visits('dialogue'), self.visits('article'))
        self.assertEqual(self.db.execute("SELECT count(*) FROM jobs WHERE error='skipped' AND tries=1").fetchone()[0], 2)

    def test_fill_missing_partner_without_reassigning_its_rank(self):
        self.extend(2, 1)
        self.extend(3, 3)
        self.assertEqual(sorted(self.visits('article')), sorted(self.visits('dialogue')))

    def test_article_extension_keeps_future_reservations_in_round_order(self):
        self.extend(14, 14)
        self.db.execute("UPDATE jobs SET chars=20,tries=1 WHERE kind='article' AND rank=1 AND source='a'")
        self.db.execute("UPDATE jobs SET tries=1,error='skipped' WHERE kind='article' AND rank=1 AND source='b'")
        # Keep a2 and the distant a8 reservation, plus every historical dialogue.
        self.db.execute("DELETE FROM jobs WHERE kind='article' AND tries=0 "
                        "AND NOT (source='a' AND rank IN (2,8))")
        self.db.commit()
        old = self.visits('dialogue')
        reserved = self.db.execute("SELECT id FROM jobs WHERE kind='article' AND source='a' AND rank=8").fetchone()[0]
        run = dict(self.config['run'], target_pretrain_docs=11)
        queue = article_rotation.remaining_queue(self.db, run, 1)
        titles = [self.db.execute("SELECT json_extract(data,'$.title') FROM jobs WHERE id=?", (job,)).fetchone()[0]
                  for job,_ in queue]
        self.assertEqual(titles, ['a2','b2','a3','b1','a4','b2','a5','b1','a6','a7','a8','a9','a10'])
        self.assertEqual(list(queue)[10][0], reserved)
        self.assertEqual(old, self.visits('dialogue'))
        self.assertEqual(list(article_rotation.remaining_queue(self.db, run, 1)), list(queue))

    def test_changed_weights_exclude_saturated_records_and_keep_saved_jobs(self):
        self.extend(14,14)
        self.db.execute("UPDATE jobs SET chars=10, tries=1 WHERE kind='article' AND source='b'")
        self.db.commit()
        run = dict(self.config['run'],target_pretrain_docs=12)
        article_rotation.remaining_queue(self.db,run,4)
        before = self.db.execute("SELECT id,uid,rank,chars FROM jobs WHERE chars IS NOT NULL ORDER BY id").fetchall()
        run['dialogue_source_weights'] = {'a':2,'b':1}
        queue = article_rotation.remaining_queue(self.db,run,4)
        self.assertEqual([source for _,source in queue], ['a']*20)
        self.assertEqual(before,self.db.execute("SELECT id,uid,rank,chars FROM jobs WHERE chars IS NOT NULL ORDER BY id").fetchall())

    def test_failed_job_gets_new_identity_at_end_of_its_source_queue(self):
        self.extend(14,14)
        run = self.config['run']
        queue = article_rotation.remaining_queue(self.db,run,0)
        job,source = queue.popleft()
        self.db.execute("INSERT INTO article_dispatch(job,available) VALUES(?,?)",(job,queue.mask_at_pop))
        self.db.execute("UPDATE jobs SET tries=1,error='too short' WHERE id=?",(job,))
        followup = article_rotation.later_visit(self.db,job,run)
        queue.append(*followup)
        self.db.commit()
        ids = [j for j,s in queue if s==source]
        self.assertEqual(ids[-1],followup[0])
        self.assertNotIn(job,ids)
        self.assertEqual(self.db.execute("SELECT json_extract(data,'$.generation_idx') FROM jobs WHERE id=?",(followup[0],)).fetchone()[0],2)
        self.assertEqual(list(queue),list(article_rotation.remaining_queue(self.db,run,0)))

    def test_source_with_temporarily_unavailable_records_rejoins_in_turn(self):
        queue = article_rotation.SourceQueue([(1,'a','x',None),(2,'b','y',None),(3,'c','z',None),
                                                (4,'a','v',None),(5,'c','w',None)], ['a','b','c'],'')
        self.assertEqual([queue.popleft()[0] for _ in range(3)],[1,2,3])
        queue.append(6,'b','y')
        self.assertEqual([queue.popleft()[0] for _ in range(3)],[4,6,5])

    def test_refused_record_is_not_dispatched_again(self):
        queue = article_rotation.SourceQueue([(1,'a','x',None),(2,'b','y',None),(3,'a','x',None)],
                                              ['a','b'],'')
        self.assertEqual(queue.popleft(),(1,'a'))
        queue.decline('a','x')
        self.assertEqual(list(queue),[(2,'b')])

    def test_short_article_rotation_reports_capacity_without_creating_work(self):
        self.extend(1,1)
        run = dict(self.config['run'], target_pretrain_docs=15)
        with self.assertRaisesRegex(ValueError, '14 eligible article visits'):
            article_rotation.remaining_queue(self.db, run, 0)
        self.assertFalse(self.db.execute("SELECT 1 FROM sqlite_master WHERE name='article_rotation'").fetchone())
        self.assertEqual(len(self.visits('article')), 1)


if __name__ == '__main__':
    unittest.main()
