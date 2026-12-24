import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import qwen_articles as q
import qwen_cap_run as fleet
import start_qwen_articles as starter


class CapRunTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(replica_urls=[f'http://127.0.0.1:{19240+i}/v1' for i in range(1,7)],
                        concurrency=1536, model='qwen4-local')

    def test_dependency_then_release_of_its_workers_and_free_gpu_subset(self):
        first = {i: (0, set()) for i in range(1,7)}
        first[1] = (27000, {22})
        first[2] = (44000, {33})
        last = dict(first)
        last[1] = (0, set())
        with patch.object(fleet, 'active_panes', side_effect=[[11], [], []]), patch.object(
                fleet, 'inventory', side_effect=[first, last]) as scan, patch.object(
                fleet.os, 'getsid', side_effect=lambda p: 11 if p in (11,22) else 33), patch.object(
                fleet.asyncio, 'sleep', new_callable=AsyncMock):
            free = asyncio.run(fleet.available_after_dependency())
        self.assertEqual(free, [1,3,4,5,6])
        self.assertEqual(scan.call_count, 2)
        actual = q.select_replicas(self.cfg, free)
        self.assertEqual(actual['concurrency'], 1280)
        self.assertEqual(actual['replica_urls'], [self.cfg['replica_urls'][i-1] for i in free])
        with self.assertRaises(ValueError):
            q.select_replicas(self.cfg, [0,7])
        with self.assertRaises(ValueError):
            q.select_replicas(self.cfg, [5,5])

    def test_checks_only_the_selected_endpoints(self):
        subset = q.select_replicas(self.cfg, [2,5,6])
        base = 'http://127.0.0.1:19240/v1'
        with patch.object(q, 'check_endpoint', new_callable=AsyncMock) as check:
            asyncio.run(q.wait_for_servers(None, base, subset, {}))
        self.assertEqual([c.args[1] for c in check.await_args_list], [base, *subset['replica_urls']])

    def test_one_dependent_arun_is_idempotent(self):
        config = json.dumps(dict(run=dict(exhaust_article_rotation=True))).encode()
        for exists in (False, True):
            listing = 'birget  qwen4-articles-exhaust running (bash)\n' if exists else ''
            with patch.object(sys, 'argv', ['start']), patch.object(Path, 'read_bytes', return_value=config), patch.object(
                    starter, 'run', return_value=Mock(stdout=listing)) as calls:
                starter.main()
            started = [c.args for c in calls.call_args_list if c.args[:2]==('arun','start')]
            self.assertEqual(len(started), int(not exists))
            if started:
                self.assertEqual(started[0][2], fleet.NAME)
                self.assertIn('scripts/qwen_cap_run.py run', started[0][-1])

    def test_gateway_forwards_to_healthy_backend_and_streams_the_exact_response(self):
        async def run():
            bad, good = web.Application(), web.Application()
            async def unavailable(request):
                raise web.HTTPServiceUnavailable()
            async def echo(request):
                return web.Response(body=await request.read(), content_type='application/json')
            bad.router.add_post('/v1/chat/completions', unavailable)
            good.router.add_post('/v1/chat/completions', echo)
            async with TestServer(bad) as b, TestServer(good) as g, aiohttp.ClientSession() as session:
                runner = fleet.gateway(session, [b.port, g.port])
                await runner.setup()
                try:
                    site = web.TCPSite(runner, '127.0.0.1', 0)
                    await site.start()
                    port = runner.addresses[0][1]
                    body = b'{"messages":[]}'
                    async with session.post(f'http://127.0.0.1:{port}/v1/chat/completions', data=body) as reply:
                        self.assertEqual(reply.status, 200)
                        self.assertEqual(await reply.read(), body)
                finally:
                    await runner.cleanup()
        asyncio.run(run())

    def test_ready_requires_the_listener_to_belong_to_our_worker(self):
        async def run():
            app = web.Application()
            async def models(request):
                return web.json_response({'data':[{'id':'qwen4-local','root':'/model/abc','max_model_len':65536}]})
            app.router.add_get('/v1/models', models)
            async with TestServer(app) as server, aiohttp.ClientSession() as session:
                args = (self.cfg, {'model_revision':'abc'})
                owned = Mock(pid=os.getpid(), returncode=None)
                self.assertTrue(await fleet.ready(session, server.port-19240, owned, *args))
                with self.assertRaisesRegex(RuntimeError, 'not owned'):
                    await fleet.ready(session, server.port-19240, Mock(pid=-999, returncode=None), *args)
        asyncio.run(run())

    def test_launch_drops_a_gpu_claimed_during_start_and_releases_its_own_children(self):
        async def run(folder):
            workers = {}
            launches = []
            async def spawn(role, gpus, log=None):
                launches.append((role, list(gpus)))
                done = asyncio.Event()
                code = 0 if role=='client' else fleet.BUSY if gpus==[2] else None
                process = Mock(returncode=code)
                if code is not None:
                    done.set()
                async def wait():
                    await done.wait()
                    return process.returncode
                process.wait = wait
                def stop():
                    process.returncode = 0
                    done.set()
                process.terminate.side_effect = stop
                if role=='worker':
                    workers[gpus[0]] = process
                return process
            async def ready(session, gpu, proc, cfg, run):
                return proc.returncode != fleet.BUSY
            with patch.object(fleet, 'GPU_UUID', dict.fromkeys(range(1, 7))), patch.object(
                    fleet, 'FOLDER', folder), patch.object(fleet, 'available_after_dependency',
                    AsyncMock(return_value=[1,2,3,4,5,6])), patch.object(fleet, 'spawn', spawn), patch.object(
                    fleet, 'ready', ready), patch.object(fleet, 'gateway', return_value=AsyncMock()), patch.object(
                    web, 'TCPSite', return_value=AsyncMock()):
                await fleet.serve_and_generate(dict(local_articles=self.cfg,run={'target_pretrain_docs':100}))
            used = [1,3,4,5,6]
            self.assertEqual(launches, [('worker',[i]) for i in range(1,7)] + [('client',used)])
            for gpu in used:
                workers[gpu].terminate.assert_called_once()
            workers[2].terminate.assert_not_called()
            receipt = json.loads((folder/'launch.json').read_bytes())
            self.assertEqual((receipt['gpus'], receipt['unavailable_gpus'], receipt['concurrency']), (used,[2],1280))
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(run(Path(tmp)))


if __name__ == '__main__':
    unittest.main()
