import asyncio
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import generate_articles as gen


class DirectArticlesTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((gen.ROOT/'configs/config.json').read_text())
        self.run_cfg = dict(self.config['run'],model='claude-haiku-5-5',effort_level='medium')
        self.row = dict(system_prompt='system', user_input='source', source='s', record_id='r', rank=1)
        self.prose = 'This paragraph explains the argument and the evidence for it. ' * 20
        self.text = 'A title\n\n' + self.prose.strip()
        self.reply = dict(id='msg_001', model='claude-haiku-5-5', stop_reason='end_turn',
                          content=[dict(type='thinking', thinking='private'),
                                   dict(type='text', text=json.dumps({'text': self.text}))])

    def test_native_request_and_result(self):
        request = gen.payload(self.row, self.run_cfg)
        self.assertEqual((request['system'], request['messages']), ('system', [dict(role='user', content='source')]))
        self.assertEqual(request['output_config'], {'effort':'medium','format':{'type':'json_schema','schema':gen.SCHEMA}})
        self.assertFalse(request['output_config']['format']['schema']['additionalProperties'])
        doc = gen.article(self.row, self.reply, self.run_cfg)
        self.assertEqual(doc['text'], self.text)
        self.assertNotIn('private', json.dumps(doc))
        for reason in ['refusal', 'max_tokens']:
            with self.assertRaises(ValueError):
                gen.article(self.row, dict(self.reply, stop_reason=reason), self.run_cfg)

    def test_article_requires_prose_outside_the_title_and_rejects_serialized_articles(self):
        nested = json.dumps({'title': 'A title', 'body': self.prose})
        short_body = ('One sentence. ' * 80)[:999]
        for invalid in ('Caplan Debate Status', '# ' + 'T' * 1100,
                        'A descriptive standalone title\n\n' + short_body,
                        '# A title\n\nShort.' + '\n \t' * 500, '{"title":"Title","body":""}',
                        nested, 'A title\n\n' + nested, '```json\n' + nested + '\n```'):
            with self.subTest(text=invalid[:40]), self.assertRaises(ValueError):
                gen.validated_article(json.dumps({'text': invalid}))
        for valid in (self.text, self.prose.strip(), self.text + '\n\n```json\n{"example": 1}\n```'):
            self.assertEqual(gen.validated_article(json.dumps({'text':valid})), {'text':valid})

    def test_throttled_request_admitted_once(self):
        store = Mock(run=self.run_cfg, groups={'s':{'article':{}}}, saved=0)
        store.db.execute.return_value.fetchone.return_value = (json.dumps(self.row),)
        replies = []
        for status in (429, 200):
            response = AsyncMock(status=status, headers={'retry-after':'3'})
            response.json.return_value = self.reply
            response.text.return_value = 'rate limit'
            replies.append(nullcontext(response))
        session = Mock()
        session.post.side_effect = replies
        rate = Mock(admit=AsyncMock(return_value=True))
        rate.limited.return_value = 0.
        result = asyncio.run(gen.request(store,session,1,rate,asyncio.Event()))
        self.assertEqual(result, ('saved', None))
        rate.limited.assert_called_once_with({'retry-after':'3'}, 'rate limit')
        store.release_rejection.assert_called_once_with(1)
        store.persist.assert_called_once()
        self.assertEqual(store.saved, 1)

    def test_fill_replacements_and_stop_exactly(self):
        store = Mock(queue=deque((j,'s') for j in range(20)), active={}, saved=22762,
                     target=22766, failures=[])
        attempted = []
        async def fake(store, session, job, rate, stop):
            attempted.append(job)
            if job in (0, 2):
                return 'skipped', 'refusal'
            store.saved += 1
            return 'saved', None
        with patch.object(gen,'archive_summary'), patch.object(gen,'request',fake):
            asyncio.run(gen.generate(store,self.config,'offline-test'))
        self.assertEqual((store.saved, attempted), (22766, list(range(6))))

    def test_billing_rejection_stops_admissions_and_preserves_the_record(self):
        for status, detail in [(400, 'Your credit balance is too low'), (402, 'Payment required'),
                               (429, '{"error":{"type":"billing_error"}}')]:
            with self.subTest(status=status):
                store = Mock(run=self.run_cfg)
                store.db.execute.return_value.fetchone.return_value = (json.dumps(self.row),)
                response = AsyncMock(status=status)
                response.text.return_value = detail
                session = Mock()
                session.post.return_value = nullcontext(response)
                rate = Mock(admit=AsyncMock(return_value=True))
                stop = asyncio.Event()
                with patch.object(gen.sys,'stderr'):
                    result = asyncio.run(gen.request(store,session,1,rate,stop))
                self.assertEqual(result, ('blocked', f'Anthropic HTTP {status}: billing or credit limit'))
                self.assertTrue(stop.is_set())
                store.release_rejection.assert_called_once_with(1)
                store.failed.assert_not_called()
                rate.limited.assert_not_called()
                session.post.assert_called_once()

    def test_concurrency_rejection_uses_freed_slots_and_waits_for_that_record(self):
        rate = gen.RateLimit(self.config['anthropic'])
        rate.in_http = 33
        self.assertEqual(rate.limited({'retry-after':'2'}, 'Maximum 32 concurrent requests'), 2)
        self.assertEqual((rate.server_limit, rate.blocked_until), (32, 0.))
        rate.finished()
        rate.limited({'retry-after':'3'}, 'Rate limit for output tokens')
        self.assertGreater(rate.blocked_until, 0)


if __name__ == '__main__':
    unittest.main()
