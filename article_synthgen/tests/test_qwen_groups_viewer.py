import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from itertools import islice
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from article_rotation import SourceQueue
from qwen_visit_groups import VisitGroups, replica_for
from qwen_articles import identical_prompts
import corpus_viewer as viewer


class GroupTest(unittest.TestCase):
    def test_logical_rounds_and_exact_prefix_survive_grouping_and_resume(self):
        ids = [(g*100+i,s,str(i),None) for g in range(1,13)
               for i,s in enumerate(('a','a','b','c','c'))]
        def queue(remaining):
            return SourceQueue(remaining, ['a','b','c'], '')
        reference = list(islice(queue(ids),46))
        store = Mock(queue=queue(ids),target=46,saved=0)
        plan = VisitGroups(store,4,4)
        result = []
        for _ in range(50):
            for slot,jobs in plan.fill([4]*4,46-len(result)):
                self.assertLessEqual(len(jobs),4)
                src = {j:s for j,s in reference}[jobs[0]]
                record = store.queue.records[jobs[0]]
                self.assertTrue(all(store.queue.records[j]==record for j in jobs))
                self.assertEqual(replica_for(src,record,4),slot)
                result.extend(jobs)
            if len(result)==len(reference):
                break
        self.assertCountEqual(result,[j for j,s in reference])
        turns = [j for call in store.reserve_turns.call_args_list for j,_ in call.args[0]]
        sources = {job:s for job,s,_,_ in ids}
        self.assertEqual([sources[j] for j in turns],[s for _,s in reference])
        self.assertEqual(len(set(result)),len(result))
        self.assertTrue(any(sum(store.queue.records[j]=='0' for j,_ in call.args[0])>=3
                            for call in store.reserve_turns.call_args_list))
        # Unsent staged reservations replay before the remaining jobs. No attempt was claimed.
        turns = turns[:12]
        replay = [(j,s,r,turns.index(j)+1) for j,s,r,_ in ids if j in turns]
        rest = [(j,s,r,None) for j,s,r,_ in ids if j not in turns]
        restored = queue(sorted(replay,key=lambda x:x[3])+rest)
        self.assertEqual([j for j,_ in islice(restored,len(turns))],turns)

    def test_a_group_crossing_two_reservation_windows_is_sent_whole(self):
        visits = [(i,'a','r',None) for i in range(8)]
        store = Mock(queue=SourceQueue(visits,['a'],''),target=8,saved=0)
        plan = VisitGroups(store,1,8)
        plan.stage(3)
        self.assertEqual(plan.by_slot,[0])
        plan.stage(5)
        self.assertEqual(plan.fill([8],8),[(0,list(range(8)))])
        self.assertEqual(plan.size,0)

    def test_independent_visits_share_both_messages_exactly(self):
        rows={i:dict(system_prompt=a,user_input=b,generation_idx=i) for i,(a,b) in
              enumerate([('s','a'),('s','b'),('s','a'),('t','a')])}
        self.assertEqual(list(identical_prompts(rows,list(rows))), [[0,2],[1],[3]])

    def test_decline_excludes_already_staged_siblings(self):
        rows = [(i,'a',str(i%2),None) for i in range(16)]
        store=Mock(queue=SourceQueue(rows,['a'],''),target=16,saved=0)
        groups=VisitGroups(store,1,4)
        groups.stage(15)
        store.queue.decline('a','1')
        groups.discard_declined('a','1')
        chosen=groups.fill([16],16)
        self.assertEqual(sum(len(jobs) for _,jobs in chosen),8)
        self.assertTrue(all(j%2==0 for _,jobs in chosen for j in jobs))
        self.assertEqual(groups.size,0)


class IndexTest(unittest.TestCase):
    def test_only_committed_ranks_and_crash_suffix_repair(self):
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(':memory:') as db, patch.object(viewer,'PAGE_SIZE',2):
            root=Path(tmp)
            files={k:root/k for k in ('article','dialogue')}
            db.execute('create table meta(key text primary key,value integer)')
            for k in files:
                files[k].touch()
                db.execute('insert into meta values(?,0)',(k,))
            def append(rank, commit=True):
                doc=dict(source='a',model='q4',enable_thinking=False,rank=rank,text='abc')
                with files['article'].open('a') as f:
                    f.write(json.dumps(doc)+'\n')
                if commit:
                    db.execute("update meta set value=? where key='article'",(files['article'].stat().st_size,))
            append(7)
            folder=root/'viewer'
            first=viewer.update(db,files,folder)
            key=next(iter(first['buckets']))
            page=folder/'pages'/f'{key}-0.json'
            page.write_text('[7,999]')
            append(12)
            append(8)
            append(25,False)
            second=viewer.update(db,files,folder)
            b=second['buckets'][key]
            self.assertEqual((b['count'],b['chars'],b['reasoning']),(3,9,'off'))
            self.assertEqual(json.loads(page.read_text()),[7,12])
            self.assertEqual(json.loads((folder/'pages'/f'{key}-1.json').read_text()),[8])
            again=viewer.update(db,files,folder)
            self.assertEqual(again['buckets'],second['buckets'])
