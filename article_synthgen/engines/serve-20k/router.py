"""Local OpenAI-compatible endpoint for the assigned Qwen4 engines."""
import asyncio
import json
from pathlib import Path
from aiohttp import ClientConnectorError, ClientSession, ClientTimeout, TCPConnector, web

config_path = Path(__file__).with_name("backends.json")
load = {}
cached_mtime = None
active_weights = {}

def weights():
    global cached_mtime, active_weights
    stamp = config_path.stat().st_mtime_ns
    if stamp != cached_mtime:
        parsed = {int(port): float(weight) for port, weight in json.loads(config_path.read_text()).items()}
        if not parsed or not all(19241 <= p <= 19244 and w > 0 for p, w in parsed.items()):
            raise ValueError("Invalid local backend ports or weights")
        active_weights = parsed
        for port in parsed:
            load.setdefault(port, 0)
        cached_mtime = stamp
    return active_weights

async def client(app):
    async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=3), connector=TCPConnector(limit=0), auto_decompress=False) as session:
        app["client"] = session
        yield

async def proxy(request):
    payload = await request.read()
    headers = {k: request.headers[k] for k in ("Content-Type", "Accept") if k in request.headers}
    backends = weights()
    for port in sorted(backends, key=lambda p: load[p] / backends[p]):
        load[port] += 1
        try:
            try:
                upstream = await request.app["client"].request(request.method, f"http://127.0.0.1:{port}{request.rel_url}", data=payload, headers=headers)
            except (ClientConnectorError, ConnectionError, asyncio.TimeoutError):
                continue
            async with upstream:
                if upstream.status == 503:
                    continue
                result = web.StreamResponse(status=upstream.status, headers={k: upstream.headers[k] for k in ("Content-Type","Content-Encoding","Cache-Control") if k in upstream.headers})
                await result.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await result.write(chunk)
                await result.write_eof()
                return result
        finally:
            load[port] -= 1
    return web.json_response({"error": "Qwen4 workers are starting"}, status=503)

app = web.Application(client_max_size=16 * 1024 ** 2)
app.cleanup_ctx.append(client)
app.router.add_route("*", "/{path:.*}", proxy)
web.run_app(app, host="127.0.0.1", port=19240, access_log=None)
