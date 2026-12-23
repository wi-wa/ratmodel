from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import quarantine_haiku_articles as repair


class QuarantineTest(unittest.TestCase):
    def test_interrupted_move_recovers_and_preserves_other_models(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            out = Path(tmp)/'corpus'
            out.mkdir()
            archive = Path(tmp)/'archive'
            exports = dict(article=out/'pretrain.jsonl', dialogue=out/'sft.jsonl')
            sample = lambda source,kind,rank: out/'samples'/source/kind/f'{rank}.json'
            stack.enter_context(patch.multiple(repair, OUT=out, EXPORT=exports, path=sample))
            db = sqlite3.connect(':memory:')
            stack.callback(db.close)
            db.row_factory = sqlite3.Row
            db.executescript('CREATE TABLE jobs(id INTEGER PRIMARY KEY,uid,source,kind,rank,model,tries,chars,error,current_batch);'
                             'CREATE TABLE meta(key PRIMARY KEY,value);')
            exports['dialogue'].write_bytes(b'dialogue bytes\n')
            (out/'summary.json').write_bytes(b'archived summary\n')
            lines = []
            for n, (model, text) in enumerate([('deepseek', 'Historical short sample'),(repair.MODEL, 'Title only'),
                                               (repair.MODEL, 'Title\n\n' + 'An actual article sentence. '*60)], 1):
                text = text.strip()
                doc = dict(source='s',kind='article',rank=n,record_id=str(n),comment_ids=[],generation_idx=1,
                           model=model,provider_message_id=f'msg_{n}',text=text,model_output=json.dumps({'text':text}))
                line = (json.dumps(doc)+'\n').encode()
                dest = sample('s','article',n)
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(line)
                lines.append(line)
                db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,1,?,NULL,NULL)',
                           (n, repair.identity(doc,'article'),'s','article',n,model,len(text)))
            exports['article'].write_bytes(b''.join(lines))
            db.execute("INSERT INTO meta VALUES('article',?)",(str(exports['article'].stat().st_size),))
            db.commit()
            repair.stage(db,archive)
            with patch.object(Path,'rename',side_effect=OSError('interrupted')), self.assertRaises(OSError):
                repair.install(db,archive)
            self.assertTrue(db.execute('SELECT 1 FROM meta WHERE key=?',(repair.MARKER,)).fetchone())
            repair.install(db,archive)
            repair.install(db,archive)
            self.assertEqual(exports['article'].read_bytes(), lines[0]+lines[2])
            self.assertEqual((archive/'pretrain.jsonl').read_bytes(), lines[1])
            self.assertEqual((archive/'samples/s/article/2.json').read_bytes(), lines[1])
            self.assertFalse(sample('s','article',2).exists())
            self.assertEqual(sample('s','article',1).read_bytes(), lines[0])
            self.assertEqual(exports['dialogue'].read_bytes(), b'dialogue bytes\n')
            self.assertEqual(tuple(db.execute('SELECT tries,chars FROM jobs WHERE id=2').fetchone()),(1,None))
            manifest = json.loads((archive/'manifest.json').read_bytes())
            self.assertEqual(manifest['protected_articles_sha256'],hashlib.sha256(lines[0]).hexdigest())
            self.assertEqual(db.execute("SELECT value FROM meta WHERE key='article'").fetchone()[0],
                             str(len(lines[0])+len(lines[2])))
            self.assertIsNone(db.execute('SELECT 1 FROM meta WHERE key=?',(repair.MARKER,)).fetchone())
