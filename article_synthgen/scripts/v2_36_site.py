"""Publish counters and a selected set of generated articles to the private collection."""
from collections import deque
import fcntl
import getpass
import http.client
import json
import os
from pathlib import Path
import resource
import shlex
import socket
import ssl
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'outputs/qwen4-v2-36'
RETAINED = ROOT/'outputs/qwen4-2x-continue/retained-20261220.json'
# The private site's host name is read from the environment: it names a personal account,
# so it is not kept in the repository.
HOST = os.environ.get('RATMODEL_SITE_HOST', '')
# The updater's tmux socket is under the local system folder, where local_articles.sh keeps its own.
SYSTEM = os.environ.get('RATMODEL_SYSTEM_ROOT', '')
MUX = SYSTEM+'/tmp/ratmodel-articles-local.sock'
CA = '/etc/pki/tls/certs/ca-bundle.crt'


def snapshot():
    s = json.loads((RUN/'status.json').read_bytes())
    old = json.loads(RETAINED.read_bytes())
    # Restrict the rate to a continuous period on the same worker allocation.
    start = s
    with (RUN/'client.log').open('rb') as f:
        f.seek(max(0, f.seek(0,2)-512*1024))
        for line in reversed(f.readlines()):
            try:
                row = json.loads(line)
            except (ValueError,UnicodeError):
                continue
            if row.get('pid')!=s['pid'] or row.get('state')!='running' or s['time']-row['time']>900:
                break
            if row['time']<s['time']:
                start = row
    seconds = int(s['time']-start['time'])
    rate = round((s['tokens']-start['tokens'])*3600/seconds) if seconds>=120 else None
    prev = old['totals']
    return dict(updated=int(s['time']), state=s['state'], tokens=s['tokens'], target=s['target'],
                saved=s['saved'], cap=s['cap'], gpus=s['gpus'], rate=rate, window=seconds,
                reviewed=dict(saved=prev['provisional'], tokens=prev['provisional_tokens'],
                              drafts=old['unfinished_shard']['write']['success']))


def call(token,key,data=None):
    assert key in ('progress','samples')
    if not HOST:
        raise RuntimeError('Set RATMODEL_SITE_HOST to the host name of the private site')
    conn = http.client.HTTPSConnection(HOST,timeout=18,context=ssl.create_default_context(cafile=CA))
    headers = {'OAI-Sites-Authorization':'Bearer '+token, 'Accept':'application/json'}
    body = None
    if data is not None:
        headers.update({'Content-Type':'application/json','X-Ratmodel-Update':'1'})
        body = json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()
    try:
        conn.request('GET' if data is None else 'POST','/api/'+key,body,headers)
        r = conn.getresponse()
        if r.status!=200:
            raise RuntimeError(f'Site HTTP {r.status}')
        if 'application/json' not in (r.getheader('Content-Type') or ''):
            raise RuntimeError('Unexpected response type')
        return json.loads(r.read())
    finally:
        conn.close()


def send(token,key,value,verify):
    result = call(token,key,value)
    if result.get('ok') is not True:
        raise RuntimeError('Unconfirmed write')
    if verify and call(token,key)!=value:
        raise RuntimeError('Readback failed')


def relay(address):
    # A private, single-use local socket keeps service access out of process args and logs.
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(12)
        sock.connect(address)
        token = sock.makefile('r',encoding='ascii').readline(8192).strip()
        assert token
    with (RUN/'site.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        published = 0
        last = 0
        while True:
            try:
                data = snapshot()
                final = data['state'] not in ('running','draining')
                if data['updated']>last:
                    send(token,'progress',data,published%20==0 or final)
                    published += 1
                    last = data['updated']
                    print('updated',last,data['saved'],data['tokens'],flush=True)
                if final or time.time()-last>1800:
                    return
            except Exception as exc:
                print('retry',int(time.time()),type(exc).__name__,flush=True)
                if time.time()-(RUN/'status.json').stat().st_mtime>1800:
                    return
            time.sleep(30)


def start(token):
    if not SYSTEM:
        raise RuntimeError('Set RATMODEL_SYSTEM_ROOT to the local system folder')
    cmd = ['/usr/bin/tmux','-S',MUX,'-f','/dev/null']
    if subprocess.run(cmd+['has-session','-t','=qwen36-site'],stderr=subprocess.DEVNULL).returncode==0:
        raise RuntimeError('A site updater is already running')
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp, socket.socket(socket.AF_UNIX) as sock:
        address=tmp+'/channel'
        sock.bind(address)
        sock.settimeout(15)
        sock.listen(1)
        script=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),'relay',address])
        subprocess.run(cmd+['new-session','-d','-s','qwen36-site','-c',str(ROOT),
                            'umask 077; exec '+script+' >>outputs/qwen4-v2-36/site.log 2>&1'],check=True)
        stream,_=sock.accept()
        with stream:
            stream.sendall(token.encode('ascii')+b'\n')
    print('Started progress updates')


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    mode = sys.argv[1]
    if mode=='relay':
        return relay(sys.argv[2])
    if mode=='snapshot':
        print(json.dumps(snapshot()))
        return
    token = getpass.getpass('Site access (hidden) ')
    if mode=='start':
        start(token)
    elif mode=='seed':
        samples=json.loads((RUN/'site-samples.json').read_bytes())
        send(token,'samples',samples,True)
        print('verified samples',len(samples))
        data=snapshot()
        send(token,'progress',data,True)
        print('verified progress',data)
    elif mode=='read':
        print('samples',len(call(token,'samples')),'progress',call(token,'progress'))
    else:
        raise ValueError('Unknown command')


if __name__=='__main__':
    main()
